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

VERSION = 1


def key_hash(key):
    """The hash that names a subject's files: md5 of the canonical JSON of its cache key."""
    # default=str writes a non-JSON value (a numpy scalar) as a string, so a key read
    # back from a header serializes to the same text.
    return hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def _path(folder, file_hash, kind):
    return os.path.join(folder, f"{file_hash}.{kind}")


def _write_atomic(path, write):
    # A reader must never see a half-written file: write beside it, then rename.
    tmp = f"{path}.tmp.{os.uname().nodename}.{os.getpid()}"  # two nodes may share a pid
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def write_subject(folder, key, pts, sdfs, mesh, surfaces, frame):
    """Write one subject's three files into ``folder`` and return their hash.

    Args:
        key (dict): The subject's cache key. It is stored in the header.
        pts: Sample coordinates, (n, 3).
        sdfs: Signed distances, (n, S), or (n,) for one surface. A missing surface is NaN.
        mesh (dict): The mesh vertex arrays, saved as they are (``orig_pts_0``, ..).
        surfaces (list): One name per surface.
        frame (dict): The subject's own center and scale values, if it has any.

    Raises:
        ValueError: If a row is inside two surfaces, or a surface that is present has no
            row inside it (#41).
    """
    file_hash = key_hash(key)
    pts = np.asarray(pts, dtype=np.float32)
    sdfs = np.asarray(sdfs, dtype=np.float32).reshape(len(pts), -1)
    n_groups = sdfs.shape[1] + 1

    inside = sdfs < 0  # NaN (missing surface) and exact zero are not inside
    if (inside.sum(axis=1) > 1).any():
        raise ValueError(f"{file_hash}: a row is inside two surfaces")
    group = np.where(inside.any(axis=1), inside.argmax(axis=1) + 1, 0)
    lengths = np.bincount(group, minlength=n_groups).tolist()
    for k, surface in enumerate(surfaces):
        if lengths[k + 1] == 0 and not np.isnan(sdfs[:, k]).all():
            raise ValueError(
                f"{file_hash}: surface {surface} has no samples inside it. A surface nested "
                f"inside another loses every interior point to remove_overlapping_points."
            )

    # Seeded from the hash, so writing a subject twice gives the same file.
    rng = np.random.default_rng(list(file_hash.encode()))
    order = [rng.permutation(np.flatnonzero(group == g)) for g in range(n_groups)]
    rows = np.hstack([pts, sdfs])[np.concatenate(order)]

    names = ["outside"] + [f"inside {surface}" for surface in surfaces]
    header = {
        "version": VERSION,
        "columns": ["x", "y", "z"] + [f"sdf_{surface}" for surface in surfaces],
        "surfaces": list(surfaces),
        "groups": [{"name": name, "length": n} for name, n in zip(names, lengths)],
        "frame": {name: np.asarray(value).tolist() for name, value in frame.items()},
        "key": key,
    }
    _write_atomic(_path(folder, file_hash, "rows.npy"), lambda f: np.save(f, rows))
    _write_atomic(_path(folder, file_hash, "mesh.npz"), lambda f: np.savez(f, **mesh))
    text = json.dumps(header, indent=2, default=str)
    _write_atomic(_path(folder, file_hash, "rows.json"), lambda f: f.write(text.encode()))
    return file_hash


def read_header(folder, file_hash):
    """A subject's header, or None when the subject is not complete."""
    path = _path(folder, file_hash, "rows.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        header = json.load(f)
    if header["version"] != VERSION:
        raise ValueError(f"{path}: layout version {header['version']}, expected {VERSION}")
    return header
