"""Turn meshes into the SDF samples a decoder trains on, and cache the result.

Two dataset classes, one for a single surface per subject and one for several:
:class:`SDFSamples` and :class:`MultiSurfaceSDFSamples`. Both do the same four
things per subject -- read the meshes, put them in a common frame, draw points and
compute signed distances, cache -- and the leaf helpers for each live in
``NSM/datasets/utils.py`` and ``NSM/datasets/mesh_sampling.py``.

Three things here are traps rather than details:

* **NSM never builds one of these from a config.** ``train_deep_sdf`` takes an
  already-built dataset, so ``default_config.json``'s dataset keys are a
  specification the caller translates into constructor arguments.
* **The cache key does not cover every parameter that changes the samples**
  (#19), so a run pointed at a stale cache silently reuses the old points.
* **``multiprocessing=True`` after an in-process build deadlocks** (#25) -- see
  that parameter's entry in :class:`SDFSamples`.

Coordinate conventions -- what ``center_pts``, ``norm_pts`` and ``scale_jointly``
each do, and which of them ``sigma_near``/``sigma_far`` are expressed in -- are in
``docs/ARCHITECTURE.md`` and ``docs/KNOWN_ISSUES.md`` §3; they are not
interchangeable and #3 is open against the sigma half.
"""

import gc
import hashlib
import logging
import multiprocessing
import os
import time
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import point_cloud_utils as pcu
import pymskt as mskt
import torch
import vtk
from pymskt.mesh import Mesh
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

logger = logging.getLogger(__name__)

try:
    from pympler import muppy, tracker  # asizeof, summary, muppy, tracker
except ModuleNotFoundError:
    logger.debug(
        "Pympler not installed, cannot use asizeof - if trying to debug memory usage, install pympler"
    )


today_date = datetime.now().strftime("%b_%d_%Y")


# Moved to .utils / .mesh_sampling in the §8.0 decomposition (slice A) and re-imported
# here permanently: NSM.datasets and NSM.datasets.sdf_dataset are both live import
# paths for these names (reconstruct/main.py uses both), so they are public API of
# this module, not an implementation detail of the move.
from . import sliced_cache
from .mesh_sampling import (  # noqa: F401
    read_mesh_get_sampled_pts,
    read_meshes_get_sampled_pts,
)
from .utils import (  # noqa: F401
    check_probabilities,
    check_probabilities_sum,
    combine_meshes,
    derive_seed,
    get_buffered_cube_mins_maxs,
    get_cube_mins_maxs,
    get_pts_center_and_scale,
    get_rand_uniform_pts,
    mesh_content_key,
    meshfix,
)

# --- Cache-key machinery ---------------------------------------------------------
#
# A subject's cache key answers one question: "would this exact configuration write
# these exact bytes?" It is built in three steps:
#
#   1. get_hash_params() -> a {name: value} dict of every constructor parameter that
#      changes cached content. Computed once in __init__ and stored as
#      self.hash_params (MultiSurfaceSDFSamples extends the same dict with its four
#      extra parameters).
#   2. create_hash(loc_mesh) copies that dict and adds "mesh_paths": the subject's
#      own mesh(es), each reduced to an identity token by _identity().
#   3. The dict is serialized with json.dumps(sort_keys=True) and md5'd. Sorting by
#      name is what makes the key positionless -- no entry's meaning depends on
#      where it sits, so adding or reordering entries can never silently swap two
#      parameters' roles (the LR-bug shape).
#
# An identity token is whichever of these fits what was passed:
#
#   a path        -> ("/data/subject0_bone.vtk", 51284, 1756071234.56)  # size, mtime
#   a loaded Mesh -> ("geometry", "303a4609...")                # md5 of points+faces
#   missing/None  -> ("/gone.vtk", None, None)
#
# so editing a mesh file in place moves the key (its stat changes) without anything
# re-reading mesh bytes on a cache hit.

#: Version stamp inside every cache key. Bump it when a change alters the samples a
#: subject caches while every keyed parameter stands still -- one integer instead of a
#: fresh #19. Format 2 (Aug 2026): named canonical key, content-stable identities. The
#: file layout has its own version, ``sliced_cache.VERSION``.
CACHE_FORMAT = 2


def _file_identity(path):
    """
    A path's identity in the cache key: ``(path, st_size, st_mtime)``.

    The stat is what makes an in-place mesh edit move the key without reading the file
    -- hashing full contents would read every mesh on every construction, cache hits
    included, while a stat is free (#19 (b)). A path that cannot be stat'ed (missing, or
    None for a subject's missing surface, #67) contributes ``(path, None, None)`` rather
    than raising: the samplers skip that subject a moment later.
    """
    try:
        stat_result = os.stat(path)
    except (OSError, TypeError, ValueError):
        return (str(path), None, None)
    return (str(path), stat_result.st_size, stat_result.st_mtime)


def _mesh_geometry_digest(mesh):
    """
    A loaded ``Mesh``'s identity in the cache key: md5 over its point and face bytes.

    Object identity -- ``str(mesh)`` embeds the memory address -- made any key holding a
    ``Mesh`` per-object, so it could never hit across constructions (#19 (c)). The
    geometry is what the cached samples actually depend on.
    """
    digest = hashlib.md5()
    digest.update(np.ascontiguousarray(np.asarray(mesh.points)).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(mesh.faces)).tobytes())
    return digest.hexdigest()


def _identity(value):
    """One cache-key identity token: geometry digest for a ``Mesh``, stat identity else."""
    if issubclass(type(value), Mesh):
        return ("geometry", _mesh_geometry_digest(value))
    return _file_identity(value)


def _joint_frame(subjects_pts, reference_object, buffer):
    """The ``scale_jointly`` frame: center = mean of each subject's ``reference_object``
    centroid; radius = the farthest any surface point of any subject lies from it, grown
    by ``buffer``. ``subjects_pts`` yields one list of per-surface (n, 3) arrays (or None)
    per subject. A list-valued ``reference_object`` takes the centroid of those surfaces'
    points together, e.g. both menisci of a meniscus-only model."""
    subjects_pts = list(subjects_pts)
    if isinstance(reference_object, (list, tuple)):
        centroids = [
            np.concatenate([pts[idx] for idx in reference_object]).mean(axis=0)
            for pts in subjects_pts
        ]
    else:
        centroids = [np.mean(pts[reference_object], axis=0) for pts in subjects_pts]
    center = np.mean(centroids, axis=0)
    radius = max(
        np.linalg.norm(xyz - center, axis=-1).max()
        for pts in subjects_pts
        for xyz in pts
        if xyz is not None
    )
    return center, radius * (1 + buffer)


#: A sample nearest a flagged face is dropped only when its offset from that face lies within
#: this angle of the face normal -- the region the flagged surface covers, where the true
#: surface is unknown. Offsets past the face's edge (e.g. beside and beyond a FOV cut) are
#: oblique, stay, and keep the far field supervised: dropping them left that region with no
#: samples and the model filled it with floating surface (26-42 components per femur).
EXCLUDE_CONE_COS = 0.5


def _not_nearest_flagged(mesh, pts, array_name):
    """False for each point that lies over a flagged face: its closest face has all three
    vertices flagged in the point-data array ``array_name``, and its offset is within the
    face's normal cone. All three, so the ring of unflagged surface touching the flagged
    region's rim still supervises beside it."""
    flagged = np.asarray(mesh.point_data[array_name]) != 0
    verts = np.ascontiguousarray(mesh.point_coords, dtype=np.float64)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    _, face_idx, bc = pcu.signed_distance_to_mesh(pts, verts, np.ascontiguousarray(faces, np.int64))
    tri = verts[faces[face_idx]]
    offset = pts - np.einsum("ij,ijk->ik", bc, tri)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cos = np.abs(np.einsum("ij,ij->i", offset, normal)) / np.maximum(
        np.linalg.norm(offset, axis=1) * np.linalg.norm(normal, axis=1), 1e-12
    )
    on_surface = np.linalg.norm(offset, axis=1) < 1e-9
    drop = flagged[faces].all(axis=1)[face_idx] & ((cos > EXCLUDE_CONE_COS) | on_surface)
    return torch.from_numpy(~drop)


class SDFSamples(torch.utils.data.Dataset):
    """
    Dataset class for sampling SDFs from meshes.

    Args:
        list_mesh_paths (list): List of paths to meshes
        subsample (int): Number of points each __getitem__ returns. Required, and must be
            a positive int -- there is no working default (#43).
        n_pts (int, optional): Number of points to sample. Defaults to 500000.
        p_near_surface (float, optional): Proportion of points to sample near the surface. Defaults to 0.4.
        p_further_from_surface (float, optional): Proportion of points to sample further from the surface. Defaults to 0.4.
        sigma_near (float, optional): Standard deviation/scale of the distribution for points near the surface. Defaults to 0.01.
        sigma_far (float, optional): Standard deviation/scale of the distribution for points further from the surface. Defaults to 0.1.
        rand_function (str, optional): Distribution to sample from. Defaults to 'normal'. Also supports 'laplace'.
        center_pts (bool, optional): Defaults to True.
        norm_pts (bool, optional): Defaults to False. Together they decide *whether*
            per-subject normalization runs, not which half of it: if either is True
            each subject is both centered and scaled (see ``docs/KNOWN_ISSUES.md``
            § Open on ``center_pts``/``norm_pts``). Only False/False leaves coordinates
            alone, which is what ``scale_jointly`` requires.
        scale_method (str, optional): Method to scale the points. Defaults to 'max_rad'.
        scale_jointly (bool, optional): Whether to center and scale all subjects together
            after loading (norm_and_scale_all_meshes) instead of per subject; requires
            center_pts=False and norm_pts=False. Works whether subjects are held in
            memory (``store_data_in_memory=True``) or read from the cache per batch
            (False): either way the stored data stays in the unscaled frame
            and the shared frame is applied per batch in ``__getitem__``.
            Defaults to False.
        joint_scale_buffer (float, optional): Margin added to the joint max radius when
            scale_jointly is True, so unseen subjects slightly larger than the training
            set still fit inside the model's domain. Defaults to 0.1.
        loc_save (str, optional): Directory for the cached files. Defaults to the
            LOC_SDF_CACHE environment variable, read when the dataset is constructed
            (an empty value counts as unset), else ~/.cache/nsm_sdf_cache.
        save_cache (bool, optional): Whether to save the cached files. Defaults to True.
        load_cache (bool, optional): Whether to load the cached files. Defaults to True.
        random_seed (int, optional): Seeds the sampling, and is part of the cache key.
            Every subject/surface/sigma draw gets its own seed derived from it, keyed on
            the subject's mesh *contents* rather than on list position or path, so neither
            reordering list_mesh_paths nor moving the meshes changes any subject's data.
            Defaults to None, which leaves sampling unseeded -- the historical behaviour.
            Reproducible sampling requires mskt>=0.1.21.
        reference_mesh (Mesh, str, int or list, optional): What every subject is
            similarity-registered to before sampling; None skips registration. Accepts a
            loaded Mesh, a path, an index into list_mesh_paths, or a list of paths --
            see load_reference_mesh for how each resolves. Similarity = rigid + uniform
            scale, so each subject comes out at the reference's size: between-subject
            size does not survive registration, under scale_jointly or otherwise.
            Defaults to None.
        equal_pos_neg (bool, optional): Draw half of every batch from positive-SDF
            samples and half from negative, instead of uniformly. Defaults to True.
        fix_mesh (bool, optional): Whether to fix the meshes (using meshfix). Defaults to True.
        print_filename (bool, optional): Whether to print the filename when loading. Defaults to False.
        multiprocessing (bool, optional): Build/load subjects in a Pool(n_processes).
            Also makes a reference_mesh spill to disk so workers can share it
            (see load_reference_mesh). Defaults to True.

            **A True build deadlocks if an earlier build in the same process ran with
            False** (#25). Fork-after-VTK: the Pool inherits a VTK/OpenMP state the
            in-process build left behind, and the workers sit idle forever -- no message,
            no traceback, no timeout. The trigger is narrower than "a second dataset", and
            the narrowness is the useful part: True -> True is fine (measured 2.6 s then
            0.4 s), False -> True never returns (5.7 s then nothing). Since True is this
            default, the shape that hangs is an ordinary one -- build the train split
            in-process, then the val split. Build both the same way, or build each in its
            own process. Not fixed: a `spawn` context would change behaviour nobody has
            asked for, and this constraint is cheaper than that. Worked around in
            ``test_dataset_cache.TestSeedDerivation::test_multiprocessing_does_not_change_the_data``,
            which builds its pooled dataset before its serial one for this reason.
        n_processes (int, optional): Pool size when multiprocessing. Defaults to 2.
        store_data_in_memory (bool, optional): Keep every subject's rows in memory
            (True), or keep only their path and read each batch's rows from disk
            (False). False requires save_cache=True. Defaults to False.
        debug_memory (bool, optional): Print a pympler memory-summary diff every 100th
            subject load (requires pympler installed). Defaults to False.
        test_load_times (bool, optional): Include time/size/mb_per_sec/whole_load_time
            in each disk-backed __getitem__ batch (see ``__getitem__``). Optional
            diagnostics, not batch contract: in-memory items never carry them (#22).
            Defaults to True.
        uniform_pts_buffer (float, optional): Expansion of the uniform sampling cube;
            see get_buffered_cube_mins_maxs. Part of the cache key. Defaults to 0.0.
        uniform_pts_bounds (tuple or "joint", optional): Draw the uniform samples from
            this box, the same for every subject, instead of each mesh's buffered
            bounding box. ``(mins, maxs)`` in the frame samples are drawn in, or
            ``"joint"``: the whole ``scale_jointly`` domain (shared center +/- joint
            radius), computed from the meshes' vertices before sampling. Without it,
            the part of the domain outside every mesh's own box gets no samples and the
            model can put surface there. ``"joint"`` needs ``scale_jointly=True`` and
            ``reference_mesh=None``. Part of the cache key when set. Defaults to None.
        exclude_point_data (str, optional): Name of a point-data array on each mesh. A
            sample is dropped when its closest face has all its vertices where that array
            is nonzero and it lies over that face (see ``EXCLUDE_CONE_COS``), so a flagged
            surface -- e.g. the flat cap where a scan's field of view cut the bone --
            never supervises the SDF. Single-surface only. Part of
            the cache key when set. Defaults to None (keep every sample).

    Notes:
        ``__getitem__`` returns ``(batch, idx)``: ``batch["xyz"]`` is (subsample, 3)
        and ``batch["gt_sdf"]`` (subsample,), float32, plus the load-time diagnostics
        when enabled.

        A cached subject is three files (see ``sliced_cache``) under
        ``loc_save/<Mon_DD_YYYY>/``, the date fixed at import time; lookups check every
        date folder of ``loc_save``, so hits cross dates. The cache key is a named,
        content-stable mapping -- see get_hash_params and _cache_key; keys from before
        ``cache_format`` 2 (Aug 2026) never hit again, so an old cache directory is
        reclaimable disk.
    """

    #: ``gt_sdf`` is (n,) here and (n, n_surfaces) in ``MultiSurfaceSDFSamples``.
    _flat_sdf = True

    def __init__(
        self,
        list_mesh_paths,
        subsample,
        n_pts=500000,
        p_near_surface=0.4,
        p_further_from_surface=0.4,
        sigma_near=0.01,
        sigma_far=0.1,
        rand_function="normal",
        center_pts=True,
        norm_pts=False,
        scale_method="max_rad",
        scale_jointly=False,
        joint_scale_buffer=0.1,
        loc_save=None,
        save_cache=True,
        load_cache=True,
        random_seed=None,
        reference_mesh=None,
        equal_pos_neg=True,
        fix_mesh=True,
        print_filename=False,
        multiprocessing=True,
        n_processes=2,
        store_data_in_memory=False,
        debug_memory=False,
        test_load_times=True,
        uniform_pts_buffer=0.0,
        uniform_pts_bounds=None,
        exclude_point_data=None,
    ):

        # subsample has no working default: None used to crash downstream, in
        # get_samples_per_sign, instead of here (#43).
        if not isinstance(subsample, (int, np.integer)) or subsample <= 0:
            raise ValueError(
                f"subsample must be a positive int -- the number of points each "
                f"__getitem__ returns -- got {subsample!r}."
            )

        # Resolved at call time so setting LOC_SDF_CACHE before construction works; it
        # was frozen into the signature at import time until Aug 2026 (#24). An empty
        # value counts as unset, so a caller blanking the variable gets the home-cache
        # default rather than a cache rooted at the working directory.
        if loc_save is None:
            loc_save = os.environ.get("LOC_SDF_CACHE") or os.path.join(
                os.path.expanduser("~"), ".cache", "nsm_sdf_cache"
            )

        # p_near_surface & p_further_from_surface must be >=0, <=1
        # sum of p_near_surface & p_further_from_surface must be <=1
        if isinstance(p_near_surface, (list, tuple)) & isinstance(
            p_further_from_surface, (list, tuple)
        ):
            for p_near, p_far in zip(p_near_surface, p_further_from_surface):
                check_probabilities(p_near)
                check_probabilities(p_far)
                check_probabilities_sum(p_near, p_far)
        elif isinstance(p_near_surface, float) & isinstance(p_further_from_surface, float):
            check_probabilities(p_near_surface)
            check_probabilities(p_further_from_surface)
            check_probabilities_sum(p_near_surface, p_further_from_surface)
        else:
            raise ValueError(
                "p_near_surface & p_further_from_surface must be floats or lists/tuples of floats"
            )

        self.list_mesh_paths = list_mesh_paths
        self.subsample = subsample
        # Rows drawn inside each surface, and as many outside it, per batch.
        self.samples_per_sign_ = [subsample // 2]
        self.n_pts = n_pts
        self.p_near_surface = p_near_surface
        self.p_further_from_surface = p_further_from_surface
        self.sigma_near = sigma_near
        self.sigma_far = sigma_far
        self.rand_function = rand_function
        self.center_pts = center_pts
        self.norm_pts = norm_pts
        self.scale_method = scale_method
        self.scale_jointly = scale_jointly
        self.joint_scale_buffer = joint_scale_buffer
        self.loc_save = loc_save
        self.random_seed = random_seed
        self.reference_mesh = reference_mesh
        self.equal_pos_neg = equal_pos_neg
        self.fix_mesh = fix_mesh
        self.load_cache = load_cache
        self.save_cache = save_cache
        self.print_filename = print_filename
        self.multiprocessing = multiprocessing
        self.n_processes = n_processes
        self.store_data_in_memory = store_data_in_memory
        self.debug_memory = debug_memory
        self._memory_tracker = None
        self._memory_counter = 0
        self.test_load_times = test_load_times
        self.uniform_pts_buffer = uniform_pts_buffer
        self.uniform_pts_bounds = uniform_pts_bounds
        self.exclude_point_data = exclude_point_data
        self._joint_uniform_frame = None

        # if store_data_in_memory is False & save_cache is False, then raise error
        if (self.store_data_in_memory is False) and (self.save_cache is False):
            raise ValueError(
                "If store_data_in_memory is False, then save_cache must be True."
                "when data not stored in memory, it is loaded from disk - but data is"
                "not saved to disk when save_cache is False."
            )

        # set defaults so can use same 'norm_and_scale_all_meshes' function
        # for single and multiple meshes. The hasattr guards are an initialization-order
        # contract: a subclass that wants its own values (MultiSurfaceSDFSamples does)
        # must set these attributes BEFORE calling super().__init__.
        if not hasattr(self, "reference_object"):
            self.reference_object = 0
        if not hasattr(self, "n_meshes"):
            self.n_meshes = 1

        self.max_radius = None
        self.center = None

        # preprocess inputs before proceeding
        self.preprocess_inputs()
        if isinstance(self.uniform_pts_bounds, str):
            self._resolve_joint_uniform_bounds()

        # Computed BEFORE load_reference_mesh, which mutates reference_mesh (an int or
        # path becomes a loaded Mesh; under multiprocessing, None plus a spill path) --
        # _reference_identity resolves the constructor's form.
        self.hash_params = self.get_hash_params()

        if save_cache is True:
            self.cache_folder = os.path.join(self.loc_save, today_date)
            os.makedirs(self.cache_folder, exist_ok=True)

        # get the combinations of points and sigmas to sample
        self.pt_sample_combos = self.get_pt_sample_combos()

        # preallocate reference mesh path to None
        self.reference_mesh_path = None

        if self.reference_mesh is not None:
            self.load_reference_mesh()

        # function to allow calling additional internal functions from subclasses.
        self.run_before_loading_data()

        self.data = []
        # Wrap this loading loop in a multiprocessing pool
        # Guarded so sched_getaffinity only runs when DEBUG is on.
        if logger.isEnabledFor(logging.DEBUG):
            try:
                logger.debug("CPU affinity:%s", os.sched_getaffinity(0))
            except AttributeError:
                # sched_getaffinity is not available on all platforms (eg., mac/windows)
                logger.debug("CPU affinity not available on this platform")
        if self.multiprocessing is True:
            with Pool(processes=self.n_processes) as pool:
                self.data = pool.map(self.load_mesh_step, self.list_mesh_paths)
        else:
            self.data = [self.load_mesh_step(loc_mesh) for loc_mesh in self.list_mesh_paths]

        # remove mesh paths that failed to load
        self.list_mesh_paths = [
            x for idx, x in enumerate(self.list_mesh_paths) if self.data[idx] is not None
        ]
        # remove data that failed to load
        self.data = [x for x in self.data if x is not None]

        if self.scale_jointly is True:
            self.norm_and_scale_all_meshes()

    def print_memory_summary(self):
        """Print a pympler summary diff every 100th call (``debug_memory=True`` only)."""
        if self._memory_tracker is None:
            self._memory_tracker = tracker.SummaryTracker()

        # every 100th iteration, print the memory summary
        if self._memory_counter % 100 == 0:
            self._memory_tracker.print_diff()

            # all_objects = muppy.get_objects()
            # numpy_arrays = [obj for obj in all_objects if isinstance(obj, np.ndarray)]
            # refs = gc.get_referrers(numpy_arrays[0])
            # print('REFERENCES TO NUMPY ARRAY')
            # print(refs)
        # size_info = asizeof.asized(self, detail=1)
        # print(size_info)
        # all_objects = muppy.get_objects()
        # memory_summary = summary.summarize(all_objects)
        # if self._memory_summary is not None:
        # self._memory_summary = memory_summary

        self._memory_counter += 1

    def run_before_loading_data(self):
        """Subclass hook, called after setup but before any subject loads."""
        pass

    def load_mesh_step(self, loc_mesh):
        """
        Per-subject worker: build or load one subject via ``get_sample_data_dict``.

        Returns its result unchanged -- the subject's entry of ``self.data``, or None
        for a failed subject, which ``__init__`` then drops from ``list_mesh_paths``
        and ``data``.
        """
        logger.debug("Loading mesh: %s", loc_mesh)

        if self.debug_memory is True:
            self.print_memory_summary()

        if self.multiprocessing is True:
            try:
                os.sched_setaffinity(0, range(multiprocessing.cpu_count()))
            except AttributeError:
                # sched_setaffinity is not available on all platforms (eg., mac/windows).
                # Forking a Pool worker resets CPU affinity on Linux; elsewhere there is
                # nothing to reset, so skipping it is the correct no-op rather than a
                # degraded path. Matches the guard on sched_getaffinity above.
                pass
        data = self.get_sample_data_dict(loc_mesh)

        if data is None:
            logger.warning("Skipping mesh: %s", loc_mesh)
            logger.warning("Error in loading")

        logger.debug("Data type: %s", type(data))
        logger.debug("Finished loading mesh: %s", loc_mesh)

        gc.collect()

        return data

    def _subject_new_pts(self, subject):
        """One subject's ``new_pts`` array per surface, None for a missing surface (#67)."""
        mesh = subject["mesh"]
        if isinstance(mesh, str):
            mesh = np.load(mesh)
        names = [f"new_pts_{mesh_idx}" for mesh_idx in range(self.n_meshes)]
        return [mesh[name] if name in mesh else None for name in names]

    def _resolve_joint_uniform_bounds(self):
        """Turn ``uniform_pts_bounds="joint"`` into the ``scale_jointly`` domain box.

        Reads every subject's vertices once, before any sampling -- the same points
        ``norm_and_scale_all_meshes`` later computes the frame from, which checks the two
        agree.
        """
        if self.uniform_pts_bounds != "joint":
            raise ValueError(f"uniform_pts_bounds must be (mins, maxs) or 'joint'")
        if self.scale_jointly is not True or self.reference_mesh is not None:
            raise ValueError(
                "uniform_pts_bounds='joint' needs scale_jointly=True and reference_mesh=None: "
                "with registration the frame is unknown until every mesh is registered. "
                "Pass explicit (mins, maxs) instead."
            )

        def vertices(loc):
            locs = loc if isinstance(loc, (list, tuple)) else [loc]
            out = []
            for loc_ in locs:
                if loc_ is None:
                    out.append(None)
                    continue
                mesh = loc_ if isinstance(loc_, Mesh) else Mesh(loc_)
                if self.fix_mesh is True:
                    meshfix(mesh)
                out.append(np.asarray(mesh.point_coords, dtype=np.float64))
            return out

        center, radius = _joint_frame(
            (vertices(loc) for loc in self.list_mesh_paths),
            self.reference_object,
            self.joint_scale_buffer,
        )
        self._joint_uniform_frame = (*center, radius)
        self.uniform_pts_bounds = ((center - radius).tolist(), (center + radius).tolist())
        logger.info("uniform_pts_bounds='joint' -> center %s, radius %.4g", center, radius)

    def norm_and_scale_all_meshes(self):
        """
        Compute the shared frame for every subject (``scale_jointly=True``).

        The shared center is the across-subject mean of each subject's
        ``reference_object`` surface centroid -- the other surfaces follow the reference,
        they do not pull on it. The shared scale is the largest radius any surface of any
        subject reaches from that center, grown by ``joint_scale_buffer`` so unseen
        subjects slightly larger than the training set still land inside the model's
        domain. One frame for everyone removes per-subject position/size as a source of
        variation.

        Nothing is rescaled here: the result is stored as ``self.center`` /
        ``self.max_radius`` and applied per batch in ``__getitem__``, so cached rows
        and rows held in memory alike stay in the unscaled frame.
        """
        logger.debug("Computing centering and scaling...")
        tic = time.time()
        center, max_radius = _joint_frame(
            (self._subject_new_pts(subject) for subject in self.data),
            self.reference_object,
            self.joint_scale_buffer,
        )
        if self._joint_uniform_frame is not None and not np.allclose(
            (*center, max_radius), self._joint_uniform_frame, rtol=1e-4, atol=1e-3
        ):
            raise RuntimeError(
                f"uniform_pts_bounds='joint' sampled the domain {self._joint_uniform_frame} "
                f"(center, radius) but the loaded data gives {(*center, max_radius)}."
            )

        self.max_radius = np.float32(max_radius)
        self.center = center.astype(np.float32)
        toc = time.time()
        logger.info("Finished computing centering and scaling in %.3fs", toc - tic)
        logger.info("\tMax radius: %s", self.max_radius)
        logger.info("\tCenter: %s", self.center)

    def preprocess_inputs(self):
        """
        Validate/normalize constructor inputs before any data loads. Subclasses extend.

        Raises:
            ValueError: If ``scale_jointly`` is combined with ``center_pts`` or
                ``norm_pts`` -- joint scaling requires untouched per-subject coordinates.
        """

        if self.scale_jointly is True:
            if self.center_pts is True:
                raise ValueError(
                    "Scale jointly assumes centering at end... so center should be False"
                )
            if self.norm_pts is True:
                raise ValueError(
                    "Scale jointly assumes normalizing at end... so norm should be False"
                )

    def get_sample_data_dict(self, loc_mesh):
        """
        Load one subject from the cache, or build it from its mesh(es).

        A hit (``load_cache=True`` and a ``<hash>.rows.json`` anywhere under ``loc_save``)
        reads the header. A ``<hash>.npz`` from before the sliced cache is converted first
        (``_npz_cache_migration``) and is then a hit. A miss samples the subject (``_build_subject``), groups and
        shuffles its rows (``sliced_cache.group_rows``) and, with ``save_cache=True``,
        writes its three files.

        Args:
            loc_mesh (str or list): The subject's mesh path(s)

        Returns:
            dict or None: ``rows``, ``group_lengths`` and ``mesh``. ``rows`` is the path of
            ``<hash>.rows.npy`` and ``mesh`` the path of ``<hash>.mesh.npz``; with
            ``store_data_in_memory=True`` they are the rows array and the dict of vertex
            arrays. None when the mesh failed to load: ``__init__`` then drops the subject.
        """
        key = self._cache_key(loc_mesh)
        file_hash = sliced_cache.key_hash(key)
        surfaces = getattr(self, "mesh_names", None) or list(range(self.n_meshes))
        found = self.find_hash(f"{file_hash}.rows.json") if self.load_cache is True else []
        if self.load_cache is True and not found:
            # Transitional: a subject cached before the sliced cache is converted.
            old = self.find_hash(f"{file_hash}.npz")
            if old:
                from ._npz_cache_migration import convert

                found = convert(old[0], key, surfaces)

        if found:
            folder = os.path.dirname(found[0])
            header = sliced_cache.read_header(folder, file_hash)
            lengths = [group["length"] for group in header["groups"]]
        else:
            data = self._build_subject(loc_mesh)
            if data is None:
                return None
            rows, lengths = sliced_cache.group_rows(data["xyz"], data["gt_sdf"])
            # A missing surface has no vertices and gets no entry.
            mesh = {
                f"{name}_{idx}": np.asarray(pts)
                for name in ("orig_pts", "new_pts")
                for idx, pts in enumerate(data[name])
                if pts is not None
            }
            if self.save_cache is True:
                folder = self.cache_folder
                sliced_cache.write_subject(folder, key, rows, lengths, mesh, surfaces)

        if found or self.store_data_in_memory is False:
            rows = sliced_cache.subject_file(folder, file_hash, "rows.npy")
            mesh = sliced_cache.subject_file(folder, file_hash, "mesh.npz")
            if self.store_data_in_memory is True:
                rows = np.load(rows)
                with np.load(mesh) as arrays:
                    mesh = dict(arrays)

        return {"rows": rows, "group_lengths": lengths, "mesh": mesh}

    def _build_subject(self, loc_mesh):
        """
        Sample one subject cold -- the per-combo sampling loop, the class-specific
        half of ``get_sample_data_dict``. Each ``pt_sample_combos`` entry is drawn
        via ``read_mesh_get_sampled_pts``, with a per-combo seed derived from
        ``random_seed`` and keyed on the mesh contents.

        Returns:
            dict or None: ``xyz``, ``gt_sdf``, ``orig_pts`` and ``new_pts``; None when
            the mesh failed to load.
        """
        logger.debug("Creating SDF Samples")
        if self.print_filename is True:
            logger.debug("%s", loc_mesh)
        data = {
            "xyz": torch.zeros((self.n_pts, 3)),
            "gt_sdf": torch.zeros((self.n_pts)),
        }
        pts_idx = 0

        if self.multiprocessing is True:
            if self.reference_mesh_path is not None:
                reference_mesh = Mesh(self.reference_mesh_path)
            else:
                reference_mesh = None
        else:
            reference_mesh = self.reference_mesh

        logger.debug("type of reference mesh: %s", type(reference_mesh))
        logger.debug("ref mesh path: %s", self.reference_mesh_path)

        # Keyed on the mesh contents, not on the subject's index and not on the cache
        # hash: an index would resample every subject when the list is reordered, and
        # the cache hash contains the mesh path, so it would resample everyone when
        # the data is moved. Read once here rather than per combo.
        content_key = mesh_content_key(loc_mesh) if self.random_seed is not None else None
        keep = torch.ones(self.n_pts, dtype=torch.bool)

        for idx_, (n_pts_, sigma_) in enumerate(self.pt_sample_combos):
            # A zero-count combo (p_near_surface=0, p_further_from_surface=0, or the
            # two summing to 1) samples nothing; passing it through would crash in
            # point_cloud_utils on an empty point cloud (#23). The seed key stays
            # idx_, so skipping one combo does not re-seed the others.
            if n_pts_ == 0:
                continue
            result_ = read_mesh_get_sampled_pts(
                loc_mesh,
                sigma=sigma_,
                n_pts=n_pts_,
                rand_function=self.rand_function,
                center_pts=self.center_pts,
                norm_pts=self.norm_pts,
                scale_method=self.scale_method,
                get_random=True,
                fix_mesh=self.fix_mesh,
                register_to_mean_first=False if reference_mesh is None else True,
                mean_mesh=reference_mesh,
                uniform_pts_buffer=self.uniform_pts_buffer,
                uniform_pts_bounds=self.uniform_pts_bounds,
                seed=derive_seed(self.random_seed, content_key, idx_),
            )

            if result_ is None:
                return None

            xyz_ = result_["pts"]
            sdfs_ = result_["sdf"]

            data["xyz"][pts_idx : pts_idx + n_pts_, :] = torch.from_numpy(xyz_).float()
            data["gt_sdf"][pts_idx : pts_idx + n_pts_] = torch.from_numpy(sdfs_).float()
            if self.exclude_point_data is not None:
                keep[pts_idx : pts_idx + n_pts_] = _not_nearest_flagged(
                    result_["new_mesh"][0], xyz_, self.exclude_point_data
                )
            pts_idx += n_pts_

            if "orig_pts" not in data:
                # First combo that actually ran -- not necessarily combo 0, which a
                # zero count skips. Convert list of arrays to tensors.
                data["orig_pts"] = [torch.from_numpy(pts).float() for pts in result_["orig_pts"]]
                data["new_pts"] = [torch.from_numpy(pts).float() for pts in result_["new_pts"]]

        data["xyz"] = data["xyz"][keep]
        data["gt_sdf"] = data["gt_sdf"][keep]

        return data

    def get_pt_sample_combos(self):
        """
        The three sampling passes: near-surface, far-surface, and uniform.

        Counts follow ``p_near_surface`` / ``p_further_from_surface``; whatever the two
        (truncated) shares leave of ``n_pts`` is drawn uniformly from the buffered cube,
        marked by sigma None.

        Returns:
            list: List of [n_pts, sigma] pairs, one per pass
        """

        n_p_near_surface = int(self.n_pts * self.p_near_surface)
        n_p_further_from_surface = int(self.n_pts * self.p_further_from_surface)
        n_p_random = self.n_pts - n_p_near_surface - n_p_further_from_surface

        pt_sample_combos = [
            [n_p_near_surface, self.sigma_near],
            [n_p_further_from_surface, self.sigma_far],
            [n_p_random, None],
        ]

        return pt_sample_combos

    def find_hash(self, filename):
        """
        Look for a cache file by name in ``loc_save`` and in each folder directly inside it.

        The date folders are checked by path, so a cache written on an earlier day still
        hits and no folder of cache files is listed. A file deeper than that is not found.

        Args:
            filename (str): A cache file's name, e.g. ``<hash>.rows.json``.

        Returns:
            list: Zero or one path(s); the first match wins.
        """
        if not os.path.isdir(self.loc_save):
            return []
        folders = [self.loc_save] + sorted(
            entry.path for entry in os.scandir(self.loc_save) if entry.is_dir()
        )
        for folder in folders:
            path = os.path.join(folder, filename)
            if os.path.exists(path):
                logger.info("File found in cache: %s", path)
                return [path]
        return []

        return files

    def load_reference_mesh(self):
        """
        Resolve ``reference_mesh`` into a loaded ``Mesh`` -- or a path workers reload.

        Accepted forms: a ``Mesh``, used as-is; a path string; an int, indexing
        ``list_mesh_paths`` -- a multi-surface subject resolves to its registration
        surface(s), ``mesh_to_scale``, combined into one mesh when that is a list
        (#61); or a list of paths, indexed by ``reference_object``.

        With ``multiprocessing=True`` the mesh is then written to a timestamped ``.vtk``
        in the cache folder and ``self.reference_mesh`` set back to None: pool workers
        reload it from ``self.reference_mesh_path`` rather than receiving the object
        itself, and the timestamp keeps concurrent runs' reference meshes apart.

        Raises:
            TypeError: If reference mesh is not a string, int, list of strings, or
                mesh.Mesh object
        """

        logger.debug("Loading reference mesh:  %s", self.reference_mesh)

        if issubclass(type(self.reference_mesh), Mesh):
            pass
        elif isinstance(self.reference_mesh, int):
            if isinstance(self.list_mesh_paths[0], (str, Mesh)):
                self.reference_mesh = Mesh(self.list_mesh_paths[self.reference_mesh])
            elif isinstance(self.list_mesh_paths[0], (list, tuple)):
                # Multi-surface subject: the reference is the surface(s) that drive
                # registration -- combined into one mesh when mesh_to_scale is a list.
                subject = self.list_mesh_paths[self.reference_mesh]
                if isinstance(self.mesh_to_scale, (list, tuple)):
                    meshes = [Mesh(subject[idx]) for idx in self.mesh_to_scale]
                    self.reference_mesh = combine_meshes(meshes, list(range(len(meshes))))
                else:
                    self.reference_mesh = Mesh(subject[self.mesh_to_scale])
            else:
                raise TypeError("provided list_meshes wrong type")
        elif isinstance(self.reference_mesh, str):
            self.reference_mesh = Mesh(self.reference_mesh)
        elif isinstance(self.reference_mesh, list):
            # below will throw error in SDFSamples, but will work in MultiSurfaceSDFSamples
            # where self.mesh_to_scale is defined & a list/tuple type likely
            # (reference_object vs mesh_to_scale: see the MultiSurfaceSDFSamples docstring)
            self.reference_mesh = Mesh(self.reference_mesh[self.reference_object])
        else:
            raise TypeError(
                "Reference mesh must be a string, list of strings, or mesh.Mesh object, not",
                type(self.reference_mesh),
            )

        logger.debug("type of reference mesh: %s", type(self.reference_mesh))

        if self.multiprocessing is True:
            # update reference mesh path to be a has on the current time - so as to not end up with
            # multiple training runs of different tissues using the same reference mesh.
            # this happens because the random seed is set - so all models get the same random number.
            hashed_time = hashlib.md5(str(int(time.time())).encode()).hexdigest()
            self.reference_mesh_path = os.path.join(
                self.cache_folder, f"REFERENCE_MESH_{hashed_time}.vtk"
            )
            self.reference_mesh.save_mesh(self.reference_mesh_path)
            self.reference_mesh = None

    def _reference_identity(self):
        """
        ``reference_mesh``'s contribution to the cache key, content-stable.

        Resolution mirrors ``load_reference_mesh``, from the constructor's form: an int
        indexes ``list_mesh_paths`` (a multi-surface subject resolves to its
        ``mesh_to_scale`` surface(s)), a list is indexed by ``reference_object``, and
        the resulting path(s) -- or a directly-passed ``Mesh`` -- go through
        ``_identity``. A raw int used to be hashed as itself, so reordering
        ``list_mesh_paths`` re-aimed the reference while the key stood still -- the
        positional-coupling defect one level up.
        """
        reference = self.reference_mesh
        if reference is None:
            # No registration happens, so there is nothing to key.
            return None
        if issubclass(type(reference), Mesh):
            # A loaded mesh: key its geometry, not its object id.
            return _identity(reference)
        if isinstance(reference, int):
            # An index into list_mesh_paths: resolve to that subject's actual file(s),
            # so the key follows the file rather than the list position.
            subject = self.list_mesh_paths[reference]
            if isinstance(subject, (list, tuple)):
                # Multi-surface subject: the reference is the surface(s) that drive
                # registration, i.e. mesh_to_scale (an int, or a list to combine).
                to_scale = self.mesh_to_scale
                indices = to_scale if isinstance(to_scale, (list, tuple)) else [to_scale]
                return [_identity(subject[idx]) for idx in indices]
            # Single-surface subject: one path.
            return [_identity(subject)]
        if isinstance(reference, str):
            # A path, given directly.
            return [_identity(reference)]
        if isinstance(reference, (list, tuple)):
            # A list of per-surface paths: the reference is the reference_object'th.
            return [_identity(reference[self.reference_object])]
        # Any other type is refused by load_reference_mesh a moment after this runs.
        return [str(reference)]

    def get_hash_params(self):
        """
        The named entries of the cache key: everything, besides the subject's own
        meshes, that changes what ``get_sample_data_dict`` writes into the cache.

        ``cache_format`` versions the key itself (see ``CACHE_FORMAT``). Deliberately
        absent, settled in the section 8.0.F statement: ``joint_scale_buffer`` (the
        shared frame is stored on the dataset and applied per batch -- it never touches
        a cached byte) and ``mesh_names`` (names the surfaces, does not change samples).

        Returns:
            dict: ``{name: value}``, canonically serialized by ``create_hash``
        """

        return {
            "cache_format": CACHE_FORMAT,
            "n_pts": self.n_pts,
            "p_near_surface": self.p_near_surface,
            "p_further_from_surface": self.p_further_from_surface,
            "sigma_near": self.sigma_near,
            "sigma_far": self.sigma_far,
            "center_pts": self.center_pts,
            "norm_pts": self.norm_pts,
            "scale_method": self.scale_method,
            "rand_function": self.rand_function,
            "reference_mesh": self._reference_identity(),
            "fix_mesh": self.fix_mesh,
            "scale_jointly": self.scale_jointly,
            "uniform_pts_buffer": self.uniform_pts_buffer,
            "random_seed": self.random_seed,
            # Keyed only when set, so every cache written without it still hits.
            **({"exclude_point_data": self.exclude_point_data} if self.exclude_point_data else {}),
            **(
                {"uniform_pts_bounds": np.round(self.uniform_pts_bounds, 6).tolist()}
                if self.uniform_pts_bounds is not None
                else {}
            ),
        }

    def _cache_key(self, loc_mesh):
        """
        One subject's cache key: ``hash_params`` (see ``get_hash_params``) plus
        ``mesh_paths``, one identity per mesh in surface order (``_identity``), so an
        in-place edit moves the key. ``subsample`` is not in the key: batch size is a
        serving parameter and changes no cached byte. The key is stored in the subject's
        header.
        """
        meshes = loc_mesh if isinstance(loc_mesh, (list, tuple)) else [loc_mesh]
        return dict(self.hash_params, mesh_paths=[_identity(mesh) for mesh in meshes])

    def create_hash(self, loc_mesh):
        """The hash that names one subject's cache files: ``sliced_cache.key_hash`` of
        its ``_cache_key``."""
        return sliced_cache.key_hash(self._cache_key(loc_mesh))

    def __len__(self):
        """Number of subjects that loaded successfully (failures are dropped)."""

        return len(self.data)

    def __getitem__(self, idx):
        """
        One training batch for subject ``idx``: ``sliced_cache.sample_rows`` on the
        subject's rows. A disk-backed subject is read through a memmap. Under joint
        scaling the shared center and scale are applied here, to the batch.

        With ``equal_pos_neg``, surface k gets ``samples_per_sign_[k]`` rows inside it
        and as many outside it; without, rows are drawn from all groups by size.

        Args:
            idx (int): Subject index

        Returns:
            tuple: ``(batch, idx)``. ``batch["xyz"]`` is (subsample, 3) and
            ``batch["gt_sdf"]`` (subsample,), or (subsample, n_surfaces) in
            ``MultiSurfaceSDFSamples``, float32. With ``test_load_times=True`` a
            disk-backed batch also has ``time`` (seconds to read the rows), ``size``
            (MB read), ``mb_per_sec`` and ``whole_load_time`` (#22).
        """
        tic = time.time()
        subject = self.data[idx]
        rows = subject["rows"]
        on_disk = isinstance(rows, str)
        if on_disk:
            # Opened in the call: a mapping held on the dataset would be shared by
            # every DataLoader worker.
            rows = np.load(rows, mmap_mode="r")
        shares = self.samples_per_sign_ if self.equal_pos_neg is True else []
        batch = sliced_cache.sample_rows(rows, subject["group_lengths"], shares, self.subsample)
        read_time = time.time() - tic

        xyz = torch.from_numpy(batch[:, :3])
        sdf = torch.from_numpy(batch[:, 3] if self._flat_sdf else batch[:, 3:])
        if (self.max_radius is not None) and (self.center is not None):
            xyz = (xyz - self.center) / self.max_radius
            sdf = sdf / self.max_radius
        data_ = {"xyz": xyz, "gt_sdf": sdf}

        if (self.test_load_times is True) and on_disk:
            data_["time"] = read_time
            data_["size"] = batch.nbytes / 1e6
            data_["mb_per_sec"] = data_["size"] / read_time
            data_["whole_load_time"] = time.time() - tic

        return data_, idx


class MultiSurfaceSDFSamples(SDFSamples):
    """
    Dataset class for sampling SDFs from multiple mesh surfaces with support for
    multi-surface rigid registration.

    Extends SDFSamples to handle multiple anatomical surfaces simultaneously,
    such as bone + cartilage or medial + lateral menisci.

    Args:
        list_mesh_paths (list): One entry per subject, each a list of per-surface mesh
            paths in a fixed surface order, e.g. ``[[bone, cart], ...]``. A None entry
            marks a subject's missing surface -- accepted here, but the build path for
            it has never worked end to end (#67).

        mesh_names (list of str, optional): Human-readable names for the surfaces, in
            the same order as each subject's mesh-path list -- the one place that
            ordering is defined, which is why the names belong here rather than in a
            free-floating config key (#52). ``train_deep_sdf`` adopts them into
            ``config["mesh_names"]`` (and refuses a disagreeing config), so they end up
            in ``model_params_config.json``. Deliberately NOT in the cache key: names
            do not change sampled data.

        mesh_to_scale (int or list): Index(es) of mesh(es) to use for registration and scaling.
            - If int: Uses single mesh for registration (original behavior)
            - If list: Combines multiple meshes for joint registration
            Example: mesh_to_scale=[0, 1] for medial + lateral menisci registration

        reference_object (int or list): Index of the surface whose points anchor
            ``scale_jointly`` centering, and which element of a list-valued
            reference_mesh is used. A list centers on those surfaces together; a
            list-valued reference_mesh still needs an int.
            A separate knob from mesh_to_scale (which surface(s) drive registration
            and scaling); the two are not kept in sync, and why they are separate is
            an open question inherited from the original implementation.

        scale_all_meshes (bool): Scale using every surface's points (True, default) or
            only ``mesh_to_scale``'s (False). See read_meshes_get_sampled_pts.
        center_all_meshes (bool): Center on every surface's points (True) or only
            ``mesh_to_scale``'s (False, default).

        n_pts (int or list): Per-surface sample counts; a scalar or one-element list is
            broadcast to every surface. The per-surface floats (p_near_surface,
            p_further_from_surface, sigma_near, sigma_far) broadcast the same way.

        Other args: Same as SDFSamples parent class

    Notes:
        - When mesh_to_scale is a list, meshes are combined with the pymskt Mesh `+`
          operator (see combine_meshes)
        - Joint registration improves alignment when multiple related surfaces should
          be considered together rather than individually
        - ``__getitem__`` returns ``batch["gt_sdf"]`` with shape (subsample,
          n_surfaces): every surface's signed distance to every sampled point, not just
          the surface the point was drawn around.
    """

    _flat_sdf = False

    def __init__(
        self,
        list_mesh_paths,
        subsample,
        n_pts=500000,
        p_near_surface=0.4,
        p_further_from_surface=0.4,
        sigma_near=0.01,
        sigma_far=0.1,
        rand_function="normal",
        center_pts=True,
        norm_pts=False,
        scale_method="max_rad",
        scale_jointly=False,
        joint_scale_buffer=0.1,
        loc_save=None,
        save_cache=True,
        load_cache=True,
        random_seed=None,
        reference_mesh=None,
        equal_pos_neg=True,
        fix_mesh=True,
        print_filename=False,
        test_load_times=True,
        uniform_pts_buffer=0.0,
        uniform_pts_bounds=None,
        # Multi surface specific
        scale_all_meshes=True,
        center_all_meshes=False,
        mesh_to_scale=0,
        reference_object=0,
        store_data_in_memory=False,
        multiprocessing=True,
        debug_memory=False,
        n_processes=2,
        mesh_names=None,
    ):
        # Validate before any file I/O so a bad declaration fails at construction.
        if mesh_names is not None and len(mesh_names) != len(list_mesh_paths[0]):
            raise ValueError(
                f"mesh_names has {len(mesh_names)} entries but each subject has "
                f"{len(list_mesh_paths[0])} surfaces. The names must match each "
                f"subject's mesh-path list, in order."
            )
        self.mesh_names = mesh_names

        # if n_pts is not a list, then make it a list that is
        # the same length as the number of meshes.
        if not isinstance(n_pts, (list, tuple)):
            n_pts = [n_pts] * len(list_mesh_paths[0])
        if len(n_pts) == 1 and len(list_mesh_paths[0]) > 1:
            n_pts = n_pts * len(list_mesh_paths[0])

        # Multi surface specific
        self.mesh_to_scale = mesh_to_scale
        self.total_n_pts = sum(n_pts)
        self.scale_all_meshes = scale_all_meshes
        self.center_all_meshes = center_all_meshes
        self.n_meshes = len(list_mesh_paths[0])
        self.reference_object = reference_object

        super().__init__(
            list_mesh_paths=list_mesh_paths,
            subsample=subsample,
            n_pts=n_pts,
            p_near_surface=p_near_surface,
            p_further_from_surface=p_further_from_surface,
            sigma_near=sigma_near,
            sigma_far=sigma_far,
            rand_function=rand_function,
            center_pts=center_pts,
            norm_pts=norm_pts,
            scale_method=scale_method,
            scale_jointly=scale_jointly,
            joint_scale_buffer=joint_scale_buffer,
            loc_save=loc_save,
            save_cache=save_cache,
            load_cache=load_cache,
            random_seed=random_seed,
            reference_mesh=reference_mesh,
            equal_pos_neg=equal_pos_neg,
            fix_mesh=fix_mesh,
            print_filename=print_filename,
            store_data_in_memory=store_data_in_memory,
            multiprocessing=multiprocessing,
            n_processes=n_processes,
            debug_memory=debug_memory,
            test_load_times=test_load_times,
            uniform_pts_buffer=uniform_pts_buffer,
            uniform_pts_bounds=uniform_pts_bounds,
        )

    def preprocess_inputs(self):
        """As the parent's, plus: count the surfaces and broadcast scalar per-surface
        parameters (p_near_surface, sigma_near, ...) into per-surface lists."""
        super().preprocess_inputs()

        if isinstance(self.list_mesh_paths[0], (list, tuple)):
            self.n_meshes = len(self.list_mesh_paths[0])
        elif isinstance(self.list_mesh_paths[0], (str, Mesh)):
            self.n_meshes = len(self.list_mesh_paths)

        if not isinstance(self.p_near_surface, (list, int)):
            self.p_near_surface = [self.p_near_surface] * self.n_meshes
        if not isinstance(self.p_further_from_surface, (list, int)):
            self.p_further_from_surface = [self.p_further_from_surface] * self.n_meshes
        if not isinstance(self.sigma_near, (list, int)):
            self.sigma_near = [self.sigma_near] * self.n_meshes
        if not isinstance(self.sigma_far, (list, int)):
            self.sigma_far = [self.sigma_far] * self.n_meshes
        if not isinstance(self.n_pts, (list, int)):
            self.n_pts = [self.n_pts] * self.n_meshes

    def run_before_loading_data(self):
        """Precompute each surface's per-sign batch share before any subject loads."""
        self.get_samples_per_sign()

    def get_sample_data_dict(self, loc_meshes):
        """
        As the parent's, after appending the subject to
        ``list_meshes_started_loading.log`` in ``loc_save``: a crash mid-build names its
        subject.
        """
        if type(loc_meshes) not in (tuple, list):
            loc_meshes = [loc_meshes]

        with open(os.path.join(self.loc_save, "list_meshes_started_loading.log"), "a") as f:
            f.write(str(loc_meshes) + "\n")

        return super().get_sample_data_dict(loc_meshes)

    def _build_subject(self, loc_meshes):
        """
        As the parent's, per surface: ``gt_sdf`` is built (sum(n_pts), n_surfaces),
        with a missing (None) surface's column all-NaN; the ICP transform from the
        first combo carries into the rest; and ``remove_overlapping_points`` drops
        points labeled inside two or more surfaces.
        """
        logger.debug("Creating SDF Samples")
        if self.print_filename is True:
            logger.debug("%s", loc_meshes)

        data = {
            "xyz": torch.zeros((sum(self.n_pts), 3)),
            "gt_sdf": torch.zeros((sum(self.n_pts), len(loc_meshes))),
        }
        pts_idx = 0
        icp_transform = None

        if self.multiprocessing is True:
            if self.reference_mesh_path is not None:
                reference_mesh = Mesh(self.reference_mesh_path)
            else:
                reference_mesh = None
        else:
            reference_mesh = self.reference_mesh

        logger.debug("type of reference mesh: %s", type(reference_mesh))
        logger.debug("ref mesh path: %s", self.reference_mesh_path)

        content_key = mesh_content_key(loc_meshes) if self.random_seed is not None else None

        for idx_, (n_pts_, sigma_) in enumerate(self.pt_sample_combos):
            # A combo asked to sample nothing anywhere would crash in
            # point_cloud_utils on an empty point cloud (#23). The seed key stays
            # idx_, so skipping one combo does not re-seed the others.
            if sum(n_pts_) == 0:
                continue
            tic = time.time()
            result_ = read_meshes_get_sampled_pts(
                loc_meshes,
                sigma=sigma_,
                n_pts=n_pts_,
                rand_function=self.rand_function,
                center_pts=self.center_pts,
                norm_pts=self.norm_pts,
                scale_method=self.scale_method,
                get_random=True,
                fix_mesh=self.fix_mesh,
                register_to_mean_first=False if reference_mesh is None else True,  #
                mean_mesh=reference_mesh,  #
                uniform_pts_buffer=self.uniform_pts_buffer,
                uniform_pts_bounds=self.uniform_pts_bounds,
                # Multi surface specific
                mesh_to_scale=self.mesh_to_scale,
                scale_all_meshes=self.scale_all_meshes,
                center_all_meshes=self.center_all_meshes,
                icp_transform=icp_transform,
                seed=derive_seed(self.random_seed, content_key, idx_),
            )

            if result_ is None:
                return None

            icp_transform = result_["icp_transform"]

            toc = time.time()
            logger.debug("%s - %s: %ss", idx_, sigma_, toc - tic)

            if "orig_pts" not in data:
                # First combo that actually ran -- not necessarily combo 0,
                # which a zero count skips.
                data["orig_pts"] = result_["orig_pts"]
                data["new_pts"] = result_["new_pts"]

            xyz_ = result_["pts"]
            sdfs_ = result_["sdf"]

            data["xyz"][pts_idx : pts_idx + sum(n_pts_), :] = torch.from_numpy(xyz_).float()

            for mesh_idx, _sdfs_ in enumerate(sdfs_):
                if _sdfs_ is None:
                    # If mesh was None, fill with NaN to indicate missing data
                    # don't need this now.. but can handle training on incomplete data in the future.
                    data["gt_sdf"][pts_idx : pts_idx + sum(n_pts_), mesh_idx] = float("nan")
                else:
                    data["gt_sdf"][pts_idx : pts_idx + sum(n_pts_), mesh_idx] = torch.from_numpy(
                        _sdfs_
                    ).float()
            pts_idx += sum(n_pts_)

        # Drop points that have are labeled as being inside
        # 2 objects - clearly this is an error.
        data, in_in = self.remove_overlapping_points(data)

        return data

    def get_samples_per_sign(self):
        """
        Each surface's per-sign share of a batch: ``subsample`` split across surfaces
        in proportion to their ``n_pts``, halved per sign, truncated. Truncation means
        the shares can sum below ``subsample``; ``__getitem__`` tops the batch up with
        unconstrained draws. Stored as ``self.samples_per_sign_``.
        """
        samples_per_mesh = [
            int((n_pts_ / self.total_n_pts) * self.subsample) for n_pts_ in self.n_pts
        ]

        # setup samples per sign
        self.samples_per_sign_ = []
        for subsample_ in samples_per_mesh:
            samples_per_sign = int(subsample_ / 2)
            logger.debug("%s", samples_per_sign)
            self.samples_per_sign_.append(samples_per_sign)

    def remove_overlapping_points(self, data):
        """
        Drop points labeled inside two or more surfaces -- anatomically impossible,
        so such a point is a segmentation/meshing error and would teach the model a
        false interior.

        All-NaN columns (missing surfaces) are excluded from the count.

        Args:
            data (dict): Sample dict with ``gt_sdf`` of shape (n, n_surfaces)

        Returns:
            tuple: ``(data, n_removed)``
        """
        sdf_ = data["gt_sdf"].clone()

        # Check if we have None values (represented as NaN)
        non_none_mask = ~torch.isnan(sdf_).all(dim=0)

        if non_none_mask.sum() < 2:
            return data, 0  # Can't have overlaps with fewer than 2 surfaces

        # Only process non-None columns for overlap detection
        sdf_filtered = sdf_[:, non_none_mask]

        # "Overlapping" means inside two or more surfaces, where inside is a strictly
        # negative SDF. Count per point — a sign-sum test is equivalent to this count
        # only at exactly two surfaces.
        inside_count = torch.sum(sdf_filtered < 0, dim=1)

        out_all = torch.sum(inside_count == 0)
        in_one = torch.sum(inside_count == 1)
        in_in = torch.sum(inside_count >= 2)

        # Create mask for points to keep (not overlapping)
        keep_mask = inside_count < 2

        # Apply the mask to remove overlapping points from the full dataset
        # This preserves the None columns while removing problematic points
        data["gt_sdf"] = data["gt_sdf"][keep_mask, :]
        data["xyz"] = data["xyz"][keep_mask, :]

        logger.debug("inside_count shape %s", inside_count.shape)
        logger.debug("inside_count %s", inside_count)
        logger.debug("outside all surfaces %s", out_all)
        logger.debug("inside exactly one %s", in_one)
        logger.debug("inside two or more %s", in_in)
        logger.info("Removed %s overlapping points", in_in)

        return data, in_in

    def get_pt_sample_combos(self):
        """
        As the parent's, with per-surface counts: each pass pairs a count list and a
        sigma list, and the uniform pass carries one None per surface.

        Returns:
            list: List of [n_pts_list, sigma_list] pairs, one per pass
        """
        n_p_near_surface = [
            int(n_pts_ * p_near) for n_pts_, p_near in zip(self.n_pts, self.p_near_surface)
        ]
        n_p_further_from_surface = [
            int(n_pts_ * p_far) for n_pts_, p_far in zip(self.n_pts, self.p_further_from_surface)
        ]
        n_p_random = [
            n_pts_ - n_p_near - n_p_far
            for n_pts_, n_p_near, n_p_far in zip(
                self.n_pts, n_p_near_surface, n_p_further_from_surface
            )
        ]

        pt_sample_combos = [
            [n_p_near_surface, self.sigma_near],
            [n_p_further_from_surface, self.sigma_far],
            [
                n_p_random,
                [
                    None,
                ]
                * self.n_meshes,
            ],
        ]

        return pt_sample_combos

    def get_hash_params(self):
        """As the parent's (the per-surface lists ride in the shared entries), plus the
        multi-surface parameters -- ``mesh_to_scale`` above all: it decides which surface
        drives centering and normalization, so two runs differing in it are in different
        coordinate frames entirely (#19 (a), unkeyed until Aug 2026)."""
        params = super().get_hash_params()
        params.update(
            {
                "mesh_to_scale": self.mesh_to_scale,
                "reference_object": self.reference_object,
                "scale_all_meshes": self.scale_all_meshes,
                "center_all_meshes": self.center_all_meshes,
            }
        )
        return params
