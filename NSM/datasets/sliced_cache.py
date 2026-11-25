"""The sliced sample cache: one rows file per subject, read in contiguous runs.

A subject's samples are one float32 array ``(n_rows, 3 + S)``: x, y, z, sdf_0 .. sdf_{S-1}.
The rows are stored in ``S + 1`` groups: "outside" (inside no surface), then "inside k"
(``sdf_k < 0``) for each surface. Each group is shuffled when it is written, so a
contiguous run of a group is a uniform random subset of it.

A subject is three files named by the hash of its cache key: ``<hash>.rows.npy``,
``<hash>.mesh.npz`` (the mesh vertices) and ``<hash>.rows.json`` (the header). The header
is written last, so its presence means the subject is complete.
"""

import hashlib
import json
import os

import numpy as np
import torch

VERSION = 1
#: Contiguous runs read per group per batch. An ablation set it. It is not a user option.
RUNS_PER_GROUP = 1


def key_hash(key):
    """The hash that names a subject's files: md5 of the canonical JSON of its cache key."""
    # default=str writes a non-JSON value (a numpy scalar) as a string, so a key read
    # back from a header serializes to the same text.
    return hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def subject_file(folder, file_hash, kind):
    """Path of one of a subject's files. ``kind`` is ``rows.npy``, ``mesh.npz`` or ``rows.json``."""
    return os.path.join(folder, f"{file_hash}.{kind}")


def _write_atomic(path, write):
    # A reader must never see a half-written file: write beside it, then rename.
    tmp = f"{path}.tmp.{os.uname().nodename}.{os.getpid()}"  # two nodes may share a pid
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def group_rows(pts, sdfs):
    """A subject's samples as rows, grouped and shuffled, and the length of each group.

    Args:
        pts: Sample coordinates, (n, 3).
        sdfs: Signed distances, (n, S), or (n,) for one surface. A missing surface is NaN.

    Raises:
        ValueError: If a row is inside two surfaces, or a surface that is present has no
            row inside it (#41).
    """
    pts = np.asarray(pts, dtype=np.float32)
    sdfs = np.asarray(sdfs, dtype=np.float32).reshape(len(pts), -1)
    n_groups = sdfs.shape[1] + 1

    inside = sdfs < 0  # NaN (missing surface) and exact zero are not inside
    if (inside.sum(axis=1) > 1).any():
        raise ValueError("A row is inside two surfaces")
    group = np.where(inside.any(axis=1), inside.argmax(axis=1) + 1, 0)
    lengths = np.bincount(group, minlength=n_groups).tolist()
    for k in range(sdfs.shape[1]):
        if lengths[k + 1] == 0 and not np.isnan(sdfs[:, k]).all():
            raise ValueError(
                f"Surface {k} has no samples inside it. Is the mesh open or "
                f"degenerate? A surface nested inside another loses every interior point "
                f"to remove_overlapping_points."
            )

    # A fixed seed: the same samples give the same rows wherever the meshes are. A seed
    # from the subject's hash would change with the mesh paths, which are in the key.
    rng = np.random.default_rng(0)
    order = [rng.permutation(np.flatnonzero(group == g)) for g in range(n_groups)]
    return np.hstack([pts, sdfs])[np.concatenate(order)], lengths


def write_subject(folder, key, rows, lengths, mesh, surfaces):
    """Write one subject's three files into ``folder`` and return their hash.

    Args:
        key (dict): The subject's cache key. It is stored in the header.
        rows, lengths: What ``group_rows`` returned.
        mesh (dict): The mesh vertex arrays, saved as they are (``orig_pts_0``, ..).
        surfaces (list): One name per surface.
    """
    file_hash = key_hash(key)
    names = ["outside"] + [f"inside {surface}" for surface in surfaces]
    header = {
        "version": VERSION,
        "columns": ["x", "y", "z"] + [f"sdf_{surface}" for surface in surfaces],
        "surfaces": list(surfaces),
        "groups": [{"name": name, "length": n} for name, n in zip(names, lengths)],
        "key": key,
    }
    _write_atomic(subject_file(folder, file_hash, "rows.npy"), lambda f: np.save(f, rows))
    _write_atomic(subject_file(folder, file_hash, "mesh.npz"), lambda f: np.savez(f, **mesh))
    text = json.dumps(header, indent=2, default=str)
    _write_atomic(subject_file(folder, file_hash, "rows.json"), lambda f: f.write(text.encode()))
    return file_hash


def read_header(folder, file_hash):
    """A subject's header, or None when the subject is not complete."""
    path = subject_file(folder, file_hash, "rows.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        header = json.load(f)
    if header["version"] != VERSION:
        raise ValueError(f"{path}: layout version {header['version']}, expected {VERSION}")
    return header


def _spread(n, weights):
    """``n`` rows over the groups with probability proportional to ``weights``."""
    if n <= 0 or weights.sum() == 0:
        return torch.zeros(len(weights), dtype=torch.long)
    drawn = torch.multinomial(weights, n, replacement=True)
    return torch.bincount(drawn, minlength=len(weights))


def rows_per_group(group_lengths, samples_per_sign, subsample):
    """Rows to take from each group (outside, inside 0, ..) for one batch.

    Surface k takes ``samples_per_sign[k]`` rows from "inside k" (its negatives) and as
    many from all other groups by size (its positives). A surface with an empty "inside"
    group draws nothing. What is left of ``subsample`` is spread over all groups by size.
    """
    lengths = torch.as_tensor(group_lengths, dtype=torch.float64)
    counts = torch.zeros(len(lengths), dtype=torch.long)
    for k, n in enumerate(samples_per_sign):
        if n == 0 or lengths[k + 1] == 0:
            continue
        others = lengths.clone()
        others[k + 1] = 0
        counts[k + 1] += n
        counts += _spread(n, others)
    return counts + _spread(subsample - int(counts.sum()), lengths)


def read_group(array, start, length, n):
    """``n`` rows of the group at ``array[start : start + length]``, as contiguous runs.

    Each run starts anywhere in the group and wraps around its end. Without the wrap,
    rows near a group's ends are drawn less often.
    """
    if n == 0:
        return np.empty((0, array.shape[1]), dtype=array.dtype)
    if length < n:  # small group: all of it, repeated from a random row so no row is favoured
        whole = np.roll(array[start : start + length], int(torch.randint(length, (1,))), axis=0)
        return np.tile(whole, (-(-n // length), 1))[:n]
    pieces = []
    for run in np.array_split(np.arange(n), min(RUNS_PER_GROUP, n)):
        size = len(run)
        offset = int(torch.randint(length, (1,)))
        first = min(size, length - offset)
        pieces.append(array[start + offset : start + offset + first])
        pieces.append(array[start : start + size - first])  # the wrapped part, often empty
    return np.concatenate(pieces)


def sample_rows(array, group_lengths, samples_per_sign, subsample):
    """One batch of a subject's rows. ``subsample=None`` returns every row.

    ``array`` is the subject's rows: a memmap of ``rows.npy``, or the array in memory.
    Offsets come from torch's global generator, which the DataLoader reseeds in each
    worker each epoch.
    """
    if array.shape[0] != sum(group_lengths):
        raise ValueError(f"{array.shape[0]} rows, but the header says {sum(group_lengths)}")
    if subsample is None:
        return np.array(array)
    counts = rows_per_group(group_lengths, samples_per_sign, subsample)
    starts = np.cumsum([0] + list(group_lengths))
    return np.concatenate(
        [
            read_group(array, int(start), length, int(n))
            for start, length, n in zip(starts, group_lengths, counts)
        ]
    )
