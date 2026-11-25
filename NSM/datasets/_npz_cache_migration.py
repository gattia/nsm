"""
Convert a subject cached before the sliced cache: one ``<hash>.npz`` per subject.

Nothing here is permanent API. ``CACHE_FORMAT`` did not change with the sliced cache, so a
subject's hash is still the name of its old file.

DELETE THIS FILE once no cache written before the sliced cache (Nov 2026) is in use. The
only caller is ``SDFSamples.get_sample_data_dict``, which imports it lazily. Delete that
branch and ``testing/NSM/datasets/test_npz_cache_migration.py`` with it.
"""

import contextlib
import logging
import os
import zipfile

import numpy as np

from . import sliced_cache

logger = logging.getLogger(__name__)


def convert(npz_path, key, surfaces):
    """Write a subject's sliced cache files beside its ``.npz``, then delete the ``.npz``.

    Nothing is re-sampled. The ``.npz`` is deleted after the header is written.

    Returns:
        list: The header's path, or empty when the subject must be built: the ``.npz``
        cannot be read, and is deleted.

    Raises:
        ValueError: If ``sliced_cache.group_rows`` refuses the samples. The ``.npz`` stays.
    """
    folder = os.path.dirname(npz_path)
    header = sliced_cache.subject_file(folder, sliced_cache.key_hash(key), "rows.json")
    try:
        with np.load(npz_path) as old:
            pts, sdfs = old["pts"], old["sdfs"]
            mesh = {}
            for name in old.files:
                if name.startswith(("orig_pts_", "new_pts_")):
                    # A missing surface was saved as None, an object array, which
                    # np.load refuses to read. It gets no entry.
                    with contextlib.suppress(ValueError):
                        mesh[name] = old[name]
    except FileNotFoundError:
        # Another process converted this subject after find_hash saw the .npz.
        return [header] if os.path.exists(header) else []
    except (zipfile.BadZipFile, EOFError, ValueError):
        logger.warning("Deleting an unreadable cache file; the subject is rebuilt: %s", npz_path)
        found = []
    else:
        try:
            rows, lengths = sliced_cache.group_rows(pts, sdfs)
        except ValueError as error:
            raise ValueError(f"{npz_path} cannot be converted: {error}") from error
        sliced_cache.write_subject(folder, key, rows, lengths, mesh, surfaces)
        found = [header]
    # Two processes may convert one subject. They write the same bytes, and the second to
    # finish finds the .npz gone.
    with contextlib.suppress(FileNotFoundError):
        os.remove(npz_path)
    return found
