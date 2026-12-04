"""CIDRE shading correction (optix) as pipeline noise / scaler maps.

The pipeline corrects a chunk with two maps per channel, indexed by (z, y) and shared
by every x: ``corrected = (raw - noise).clip(0) * scaler``. The frames CIDRE works on
are exactly these (z, y) planes, one per x, so an estimated flat field ``f`` and dark
``d`` map directly: ``noise = d`` and ``scaler = mean(f) / f``.

optix and torch are imported only when a fit is made. The smoothness penalty can be
limited to some axes of the frames (``curvature_axes``), which needs the optix version
with that option: ``pip install
git+https://github.com/jimmyjam100/optix.git@cidre-curvature-axes``.
"""

from typing import Optional, Sequence, Tuple

import numpy as np


def frame_columns(
    vol,  # noqa: ANN001
    noise: np.ndarray,
    multiplier: float,
    count: int,
    min_signal: float,
    background_columns: int,
) -> np.ndarray:
    """Pick the x indices of ``count`` evenly spread frames that contain tissue.

    A frame (the (z, y) plane at x) counts if at least ``min_signal`` of its pixels
    are above ``noise * multiplier``. The trailing ``background_columns`` columns,
    which the noise map is made from, are not used.

    Parameters
    ----------
    vol : dask.array.Array
        Volume (z, y, x).
    noise : numpy.ndarray
        Noise (background) map (z, y).
    multiplier : float
        Signal threshold multiplier.
    count : int
        Frames wanted.
    min_signal : float
        Share of pixels that must be above the threshold.
    background_columns : int
        Trailing x columns that are skipped.

    Returns
    -------
    numpy.ndarray
        x indices (fewer than ``count`` if the volume has fewer frames with tissue;
        empty if none).

    Raises
    ------
    ValueError
        If no column is left after the background columns.
    """
    n_x = vol.shape[2] - max(background_columns, 0)
    if n_x < 1:
        raise ValueError("the volume has no columns left after the background columns")
    n_probe = min(n_x, max(4 * count, 64))
    probe = np.unique(np.linspace(0, n_x - 1, num=n_probe).astype(int))
    thr = noise * multiplier
    keep = []
    for x in probe:
        frame = np.asarray(vol[:, :, int(x)].compute(), dtype=np.float32)
        if float((frame > thr).mean()) >= min_signal:
            keep.append(int(x))
    if not keep:
        return np.zeros(0, dtype=int)
    take = np.linspace(0, len(keep) - 1, num=min(count, len(keep))).astype(int)
    return np.asarray(keep)[np.unique(take)]


def _resize(arr: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a smooth 2-D map to ``shape``."""
    if tuple(arr.shape) == tuple(shape):
        return arr.astype(np.float32)
    import torch
    import torch.nn.functional as fn

    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None, None]
    out = fn.interpolate(t, size=tuple(shape), mode="bilinear", align_corners=False)
    return out[0, 0].numpy()


def fit_cidre(
    frames: np.ndarray,
    dark: Optional[np.ndarray] = None,
    max_iterations: Optional[int] = None,
    dark_source: str = "estimate",
    curvature_axes: Sequence[int] = (0,),
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit CIDRE to frames (n, z, y) and return the ``(noise, scaler)`` maps (z, y).

    Parameters
    ----------
    frames : numpy.ndarray
        Raw frames, shape (n, z, y), n >= 2.
    dark : numpy.ndarray, optional
        Background map (z, y), used as ``noise`` if ``dark_source`` is
        ``"noise_map"`` or CIDRE estimates no dark.
    max_iterations : int, optional
        Iteration limit (the optix default if None).
    dark_source : {"estimate", "noise_map"}, default="estimate"
        Where ``noise`` comes from: CIDRE's own dark, or the measured ``dark`` map.
    curvature_axes : sequence of int, default=(0,)
        Axes of the (z, y) frames whose second derivative the smoothness penalty
        uses. ``(0,)`` (z only) means no penalty across y, so the flat field may
        vary freely along y; ``(0, 1)`` is the usual Laplacian.

    Returns
    -------
    noise, scaler : numpy.ndarray
        float32, shape (z, y). ``scaler = mean(flat) / flat``.

    Raises
    ------
    ValueError
        If ``dark_source`` is unknown or needs a missing ``dark``, there are fewer
        than 2 frames, or the flat field has non-positive values.
    ImportError
        If optix or torch is not installed.
    """
    if dark_source not in ("estimate", "noise_map"):
        raise ValueError(
            f"dark_source must be 'estimate' or 'noise_map', got {dark_source!r}"
        )
    if dark_source == "noise_map" and dark is None:
        raise ValueError("dark_source='noise_map' needs a dark map")
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError(f"frames must be (n >= 2, z, y), got {frames.shape}")
    try:
        import torch
        from optix.shading import CIDRE
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "optix and torch are needed: pip install "
            "git+https://github.com/jimmyjam100/optix.git@cidre-curvature-axes"
        ) from exc
    kw = {} if max_iterations is None else {"max_iterations": int(max_iterations)}
    data = torch.from_numpy(frames.astype(np.float64))
    est = CIDRE(dtype=torch.float64, curvature_axes=tuple(curvature_axes), **kw).fit(
        data
    )
    shading = est.estimates["shading"]
    flat = shading.flat.detach().cpu().numpy().astype(np.float64)
    noise = None
    if shading.dark is not None:
        noise = np.asarray(shading.dark.detach().cpu().numpy(), dtype=np.float64)
    if noise is None or dark_source == "noise_map":
        noise = np.zeros_like(flat) if dark is None else np.asarray(dark, np.float64)
    if noise.shape != flat.shape:
        noise = np.broadcast_to(noise, flat.shape)
    if not np.isfinite(flat).all() or (flat <= 0).any():
        bad = ~np.isfinite(flat) | (flat <= 0)
        fin = flat[np.isfinite(flat)]
        rng = f"{fin.min():.4g}..{fin.max():.4g}" if fin.size else "none finite"
        raise ValueError(
            "CIDRE: the flat field has non-positive or non-finite values "
            f"({bad.mean():.1%} of {flat.shape} pixels, finite range {rng}, "
            f"{frames.shape[0]} frames, frame mean {frames.mean():.4g}, "
            f"frame max {frames.max():.4g})"
        )
    scaler = flat.mean() / flat
    return noise.astype(np.float32), scaler.astype(np.float32)


def upsample_maps(
    noise: np.ndarray, scaler: np.ndarray, shape: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize both maps (smooth fields) to ``shape``, the corrections' (z, y) shape."""
    size = (int(shape[0]), int(shape[1]))
    return _resize(noise, size), _resize(scaler, size)