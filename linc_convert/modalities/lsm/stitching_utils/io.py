"""Reading and writing to files for stitching."""

import json
import math
import os
from functools import lru_cache
from glob import glob
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union, cast

import dask
import dask.array as da
import numpy as np
import tifffile
import yaml
import zarr
from dask.distributed import Client, LocalCluster

from linc_convert.modalities.lsm.stitching_utils.scan_metadata import Crop

PathLike = Union[str, Path]

STORED_AXES_ENV = "LINC_LSM_STORED_AXES"
FLIP_Y_ENV = "LINC_LSM_FLIP_Y"
BRIGHT_Z_ENV = "LINC_LSM_BRIGHT_Z"
BRIGHT_Z_REG_ENV = "LINC_LSM_BRIGHT_Z_REG"
BRIGHT_Z_PROBE_LAYER = 3
SKIP_INCOMPLETE_ENV = "LINC_LSM_SKIP_INCOMPLETE"


def flip_y_enabled() -> bool:
    """Return True if ``LINC_LSM_FLIP_Y`` is set (1/true/yes/on).

    Every chunk is then mirrored along y when it is opened. Default: off (M2).
    """
    flag = os.environ.get(FLIP_Y_ENV, "").strip().lower()
    return flag in ("1", "true", "yes", "on")


def skip_incomplete_enabled() -> bool:
    """Return True if ``LINC_LSM_SKIP_INCOMPLETE`` is set (1/true/yes/on).

    Chunk folders that are only partly downloaded are then left out of every
    chunk listing. Default: off.
    """
    flag = os.environ.get(SKIP_INCOMPLETE_ENV, "").strip().lower()
    return flag in ("1", "true", "yes", "on")


def incomplete_reason(path: PathLike) -> Optional[str]:
    """Return why a chunk folder looks partly downloaded, or None if it looks whole.

    Checks that the root and every pyramid level have a readable ``zarr.json`` and
    that every level has a ``c`` folder with at least one file. Chunk data files
    are not read.

    Parameters
    ----------
    path : str or pathlib.Path
        Chunk ``.ome.zarr`` folder.

    Returns
    -------
    str or None
        The reason, or None if the folder looks complete.
    """
    path = Path(path)
    try:
        with open(path / "zarr.json") as fh:
            meta = json.load(fh)
        levels = [
            d["path"] for d in meta["attributes"]["ome"]["multiscales"][0]["datasets"]
        ]
    except (OSError, ValueError, KeyError, IndexError) as exc:
        return f"root zarr.json missing or unreadable ({type(exc).__name__})"
    for level in levels:
        try:
            with open(path / level / "zarr.json") as fh:
                json.load(fh)
        except (OSError, ValueError) as exc:
            return f"level {level}: zarr.json missing or unreadable ({exc})"
        try:
            with os.scandir(path / level / "c") as it:
                if next(it, None) is None:
                    return f"level {level}: no chunk files"
        except OSError:
            return f"level {level}: no chunk folder"
    return None


_REPORTED: set = set()


def stored_axes_permutation() -> Tuple[int, int, int]:
    """Get the permutation from the stored chunk axes to the code's (z, y, x).

    The code uses z = depth, y = lateral (stitched) axis and x = scan direction.
    ``LINC_LSM_STORED_AXES`` names the code axis of each stored axis: ``zyx``
    (default, M2) or e.g. ``xzy`` for the stored (x, z, y) order of sub-MF283.

    Returns
    -------
    tuple of int
        ``perm`` such that ``stored.transpose(perm)`` has the axes (z, y, x).
    """
    order = os.environ.get(STORED_AXES_ENV, "zyx").strip().lower()
    if sorted(order) != ["x", "y", "z"]:
        raise ValueError(
            f"{STORED_AXES_ENV} must be a permutation of 'zyx', got {order!r}"
        )
    return tuple(order.index(a) for a in "zyx")  # type: ignore[return-value]


def discover_tile_paths(input_path: str, camera_id: int) -> List[str]:
    """List the chunk folders of one camera.

    Both ``acq-camera-01`` and ``acq-camera01`` naming are accepted.

    Parameters
    ----------
    input_path : str
        Folder containing the ``*.ome.zarr`` chunk folders.
    camera_id : int
        Camera number (1 or 2).

    Returns
    -------
    list of str
        Chunk folder paths, sorted.

    Raises
    ------
    ValueError
        If no chunk folder is found for the camera.

    Notes
    -----
    With ``LINC_LSM_SKIP_INCOMPLETE`` set, partly downloaded chunk folders are left
    out (and reported once). Chunk numbers can then have gaps.
    """
    tokens = [f"acq-camera-{camera_id:02d}", f"acq-camera{camera_id:02d}"]
    paths = sorted(
        {p for t in tokens for p in glob(os.path.join(input_path, f"*{t}*.ome.zarr"))}
    )
    if skip_incomplete_enabled():
        kept = []
        for p in paths:
            why = incomplete_reason(p)
            if why is None:
                kept.append(p)
            elif p not in _REPORTED:
                _REPORTED.add(p)
                name = os.path.basename(p)
                print(f"WARNING: skipping incomplete chunk {name}: {why}")
        paths = kept
    if not paths:
        raise ValueError(
            f"No tile folders found for camera {camera_id} "
            f"(tried tokens {tokens!r}) in {input_path}"
        )
    return paths


def open_tile_array(
    path: PathLike,
    layer: int = 0,
    chunks: Optional[Tuple[int, ...]] = None,
    block: Optional[Sequence[int]] = None,
) -> da.Array:
    """Open one pyramid level of a chunk as a lazy dask array.

    Parameters
    ----------
    path : str or pathlib.Path
        Chunk ``.ome.zarr`` folder.
    layer : int, default=0
        Pyramid level (0 = full resolution).
    chunks : tuple of int, optional
        Dask chunks; default is the stored zarr chunks.
    block : sequence of int, optional
        Target dask block shape (z, y, x), rounded down to a multiple of the stored
        chunks (fewer, larger blocks mean fewer tasks). Ignored if ``chunks`` is
        given.

    Returns
    -------
    dask.array.Array
        Lazy volume, shape (Z, Y, X); axes are reordered and y mirrored as set by
        ``LINC_LSM_STORED_AXES`` and ``LINC_LSM_FLIP_Y``.

    Raises
    ------
    FileNotFoundError
        If the chunk folder does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"raw chunk not found: {path} (this code only reads existing files)"
        )
    arr = cast(zarr.Array, zarr.open_group(str(path), mode="r")[str(layer)])
    perm = stored_axes_permutation()
    shape = tuple(arr.shape[p] for p in perm)  # (Z, Y, X) of the code
    stored_chunks = tuple(arr.chunks[p] for p in perm)
    if chunks is None and block is not None:
        chunks = tuple(
            int(min(n, max(c, (int(t) // c) * c)))
            for c, n, t in zip(stored_chunks, shape, block)
        )
    chunks = tuple(chunks) if chunks else stored_chunks
    if perm == (0, 1, 2):
        out = da.asarray(arr, chunks=chunks)
    else:
        # dask chunks of the stored array, then reorder the axes
        chunks_stored = [0, 0, 0]
        for code_axis, stored_axis in enumerate(perm):
            chunks_stored[stored_axis] = chunks[code_axis]
        out = da.asarray(arr, chunks=tuple(chunks_stored)).transpose(perm)
    return out[:, ::-1, :] if flip_y_enabled() else out


def level_range(rng: Sequence[int], size: int, layer: int) -> Tuple[int, int]:
    """Convert a full-resolution crop range to a pyramid level.

    Parameters
    ----------
    rng : sequence of int
        ``(lo, hi)`` in full-resolution pixels.
    size : int
        Size of the array axis at this level.
    layer : int
        Pyramid level (0 = full resolution).

    Returns
    -------
    tuple of int
        ``[lo, hi)`` at this level, clamped to the array (a warning is printed
        if it had to be clamped).
    """
    lo, hi = int(rng[0]) // (2**layer), int(rng[1]) // (2**layer)
    if hi > size or lo < 0:
        print(
            f"  WARNING: crop range {list(rng)} (level {layer}: {lo}:{hi}) exceeds "
            f"the array size {size}; clamped"
        )
    return max(lo, 0), min(hi, size)


def bright_z_size() -> Optional[int]:
    """Get the z window size set by ``LINC_LSM_BRIGHT_Z`` (None if unset or <= 0).

    When set, every chunk is cropped in z to the window of this many full-resolution
    planes (code z, after the axes are reordered) with the highest mean intensity.
    """
    text = os.environ.get(BRIGHT_Z_ENV, "").strip()
    size = int(text) if text else 0
    return size if size > 0 else None


def bright_z_reg_size() -> Optional[int]:
    """Get the window size the registrations were made with (``LINC_LSM_BRIGHT_Z_REG``).

    Used to stitch the whole z crop with registrations that were made on the
    brightest ``LINC_LSM_BRIGHT_Z`` windows: the windows are found again and each
    chunk is placed so that its window sits where it was registered.
    """
    text = os.environ.get(BRIGHT_Z_REG_ENV, "").strip()
    size = int(text) if text else 0
    return size if size > 0 else None


@lru_cache(maxsize=4096)
def _bright_z_start(
    path: str, z_lo: Optional[int], z_hi: Optional[int], size: int
) -> int:
    """Start (full-resolution z) of the brightest ``size`` planes within a range."""
    group = zarr.open_group(path, mode="r")
    probe = max(
        lv for lv in range(BRIGHT_Z_PROBE_LAYER + 1) if str(lv) in group
    )
    arr = open_tile_array(path, probe, chunks=(128, 128, 128))
    lo, hi = 0, arr.shape[0]
    if z_lo is not None and z_hi is not None:
        lo, hi = level_range((z_lo, z_hi), arr.shape[0], probe)
    profile = np.asarray(arr[lo:hi].mean(axis=(1, 2)).compute(), dtype=np.float64)
    width = max(1, size // 2**probe)
    if width >= len(profile):
        return int(lo) * 2**probe
    sums = np.convolve(profile, np.ones(width), mode="valid")
    return (int(lo) + int(np.argmax(sums))) * 2**probe


def bright_z_crop(
    tile_path: PathLike, crop: Crop, size: Optional[int] = None
) -> Crop:
    """Replace a crop's z range by the brightest window of the chunk.

    Parameters
    ----------
    tile_path : str or pathlib.Path
        Chunk ``.ome.zarr`` folder.
    crop : tuple
        ``(z_start, z_end, y_start, y_end)`` in full-resolution pixels; the window
        is searched inside the z range (the whole depth if None).
    size : int, optional
        Window size in full-resolution planes; default ``LINC_LSM_BRIGHT_Z``.

    Returns
    -------
    tuple
        The crop with z set to ``(start, start + size)``, unchanged if
        ``LINC_LSM_BRIGHT_Z`` is not set or the range is not larger than the size.
    """
    size = bright_z_size() if size is None else size
    if size is None:
        return crop
    z0, z1, y0, y1 = crop
    if z0 is not None and z1 is not None and int(z1) - int(z0) <= size:
        return crop
    start = _bright_z_start(
        str(tile_path), None if z0 is None else int(z0),
        None if z1 is None else int(z1), size,
    )
    return (start, start + size, y0, y1)


def window_offset(
    tile_path: PathLike,
    window_crop: Crop,
    frame_z: tuple[Optional[int], Optional[int]],
    vertical_flip: bool,
    size: int,
) -> int:
    """Row of a brightest-z window's first plane inside a (flipped) z frame.

    Parameters
    ----------
    tile_path : str or pathlib.Path
        Chunk folder.
    window_crop : tuple
        Crop in which the window was searched (the split crop).
    frame_z : tuple
        z range (full resolution) of the frame, e.g. the stitching crop; None
        entries mean the whole depth of the chunk.
    vertical_flip : bool
        Whether the frame is flipped along z (row 0 is then the last plane).
    size : int
        Window size, as given to ``bright_z_crop``.

    Returns
    -------
    int
        Full-resolution row of the window's first plane in the frame (negative if
        the window starts before the frame).
    """
    depth = int(open_tile_array(tile_path, 0).shape[0])
    z0, z1, _, _ = bright_z_crop(tile_path, window_crop, size)
    z0, z1 = (0, depth) if z0 is None or z1 is None else (int(z0), int(z1))
    f_lo = 0 if frame_z[0] is None else int(frame_z[0])
    f_hi = depth if frame_z[1] is None else int(frame_z[1])
    return f_hi - z1 if vertical_flip else z0 - f_lo


def crop_and_flip(
    tile: da.Array,
    crop: Crop,
    vertical_flip: bool,
    layer: int = 0,
    tile_path: Optional[PathLike] = None,
) -> da.Array:
    """Crop a chunk to a channel's crop and flip z if needed.

    Parameters
    ----------
    tile : dask.array.Array
        Chunk volume at pyramid level ``layer``, shape (Z, Y, X).
    crop : tuple
        ``(z_start, z_end, y_start, y_end)`` in full-resolution pixels; z
        entries may be None to keep all z.
    vertical_flip : bool
        Flip the cropped volume along z if True.
    layer : int, default=0
        Pyramid level of ``tile``; the crop is scaled to it.
    tile_path : str or pathlib.Path, optional
        Chunk folder; with ``LINC_LSM_BRIGHT_Z`` set, the z crop becomes the
        brightest window of that chunk (see ``bright_z_crop``).

    Returns
    -------
    dask.array.Array
        Lazy cropped (and possibly flipped) volume, shape (Z', Y', X).
    """
    if tile_path is not None:
        crop = bright_z_crop(tile_path, crop)
    z0, z1, y0, y1 = crop
    y_lo, y_hi = level_range((y0, y1), tile.shape[1], layer)
    vol = tile[:, y_lo:y_hi, :]
    if z0 is not None and z1 is not None:
        z_lo, z_hi = level_range((z0, z1), tile.shape[0], layer)
        vol = vol[z_lo:z_hi, :, :]
    return vol[::-1] if vertical_flip else vol


def atomic_write(path: Union[str, Path], write: Callable[[Path], Any]) -> None:
    """Write a file through a temporary name, then move it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.partial{path.suffix}")
    write(tmp)
    tmp.replace(path)


def write_yaml(path: Union[str, Path], data: dict) -> None:
    """Write a YAML file atomically, keeping the key order."""
    text = yaml.safe_dump(data, sort_keys=False)
    atomic_write(path, lambda tmp: tmp.write_text(text))


def write_tiff(path: Union[str, Path], array: np.ndarray) -> None:
    """Write a float32 TIFF atomically."""
    atomic_write(path, lambda tmp: tifffile.imwrite(tmp, array.astype(np.float32)))


def start_dask(
    memory_gb: int,
    max_threads_per_worker: int = 8,
    task_gb: Optional[float] = None,
    reserve_gb: float = 0.0,
) -> Client:
    """Start a local dask cluster limited to a total amount of memory.

    CPUs come from ``SLURM_CPUS_PER_TASK`` or the process affinity. The workers share
    ``memory_gb - reserve_gb``, spill to disk early and pause at 75% of their limit.
    With ``task_gb`` the threads are capped so that running tasks need at most 70% of
    the workers' memory. Spill files go to ``DASK_TEMPORARY_DIRECTORY`` if set.

    Parameters
    ----------
    memory_gb : int
        Total memory, in GB, that this process and dask together may use.
    max_threads_per_worker : int, default=8
        Upper bound on threads per worker; more CPUs mean more workers.
    task_gb : float, optional
        Peak memory of the largest task, in GB.
    reserve_gb : float, default=0
        Memory kept for the calling process (not given to the workers).

    Returns
    -------
    distributed.Client
        Client connected to the new cluster (``client.close()`` when done).

    Raises
    ------
    ValueError
        If ``memory_gb`` is not a positive integer, or ``reserve_gb`` leaves less
        than 1 GB for the workers.
    """
    if int(memory_gb) != memory_gb or memory_gb < 1:
        raise ValueError(f"memory_gb must be a positive integer, got {memory_gb!r}")
    usable = float(memory_gb) - float(reserve_gb)
    if usable < 1:
        raise ValueError(
            f"memory_gb {memory_gb} minus reserve_gb {reserve_gb:.1f} "
            "leaves less than 1 GB for the dask workers"
        )
    if "SLURM_CPUS_PER_TASK" in os.environ:
        n_cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    elif hasattr(os, "sched_getaffinity"):
        n_cpus = len(os.sched_getaffinity(0))
    else:
        n_cpus = os.cpu_count() or 1
    n_threads = n_cpus
    if task_gb:
        n_threads = max(1, min(n_cpus, int(0.7 * usable // float(task_gb))))
    n_workers = max(1, min(math.ceil(n_threads / max_threads_per_worker), int(usable)))
    threads = max(1, n_threads // n_workers)
    # long tcp timeouts: the scheduler runs in this process and can stall for minutes
    # on a large graph; spill early and pause before a worker nears its limit
    dask.config.set(
        {
            "distributed.comm.timeouts.tcp": "900s",
            "distributed.comm.timeouts.connect": "900s",
            "distributed.worker.memory.target": 0.55,
            "distributed.worker.memory.spill": 0.65,
            "distributed.worker.memory.pause": 0.75,
            "distributed.worker.memory.terminate": 0.95,
        }
    )
    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=threads,
        memory_limit=f"{usable / n_workers:.3f}GiB",
        dashboard_address=None,
    )
    note = ""
    if n_threads < n_cpus:
        note = (
            f"; {n_cpus - n_threads} of {n_cpus} CPUs left idle because a task "
            f"may need up to {task_gb:.1f} GiB"
        )
    print(
        f"dask: {n_workers} worker(s) x {threads} thread(s), "
        f"{usable / n_workers:.1f} GiB each ({usable:.0f} GiB of the {memory_gb} "
        f"GiB total; {reserve_gb:.1f} GiB kept for the main process){note}",
        flush=True,
    )
    return Client(cluster)