"""Background, scaler and shear corrections of a chunk."""

import math
import os
import warnings
from typing import Dict, Optional, Tuple, Union

import dask.array as da
import numpy as np
import tifffile
from dask_image.ndinterp import affine_transform

X_STRIDE = 64  # every 64th x column feeds the per-row scaler median
MIN_SCALER = 1e-3  # a row whose median signal is <= this is invalid

Array = Union[np.ndarray, da.Array]


def compute_noise_map(vol: da.Array, background_length: int) -> np.ndarray:
    """Estimate the background of every (z, y) row."""
    edge = vol[:, :, -background_length:].astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        noise = np.asarray(da.nanmedian(edge, axis=2).compute())
    return np.nan_to_num(noise, nan=0.0)


def subtract_noise(vol: Array, noise: np.ndarray) -> Array:
    """Subtract the background from every row, clipping at 0."""
    xp = da if isinstance(vol, da.Array) else np
    return xp.clip(vol - noise[:, :, None], 0, None)


def apply_corrections(vol: da.Array, noise: np.ndarray, scaler: np.ndarray) -> da.Array:
    """Apply ``(vol - noise).clip(0) * scaler`` and cast to uint16."""
    block = subtract_noise(vol.astype(np.float32), noise) * scaler[:, :, None]
    return da.clip(block, 0, 65535).astype(np.uint16)


def keep_columns(columns: np.ndarray, threshold: float, max_below: float) -> np.ndarray:
    """Choose the x columns used for every row of a tile.

    A pixel is masked if it is below ``threshold`` or not finite. A column is left
    out for all rows if more than ``max_below`` of the rows are masked there, and
    kept for all rows otherwise, so every row is measured on the same columns.

    Parameters
    ----------
    columns : numpy.ndarray
        Raw values, shape (Z, Y, n_columns).
    threshold : float
        Raw value below which a pixel is masked.
    max_below : float
        Largest share (0-1) of rows that may be masked in a kept column.

    Returns
    -------
    numpy.ndarray
        Boolean (n_columns,): True for the kept columns.
    """
    ok = np.isfinite(columns) & (columns >= threshold)
    below = 1.0 - ok.reshape(-1, columns.shape[2]).mean(axis=0)
    return below <= max_below


def calibrate_tile(
    vol: da.Array,
    background_length: int,
    threshold_multiplier: float,
    x_stride: int = X_STRIDE,
    column_mask_fraction: Optional[float] = None,
    return_signal: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Compute the noise map and the (z, y) scaler map of one chunk and channel.

    A pixel is signal if it is at least ``median(noise map) * threshold_multiplier``.
    The raw scaler is the median over x of the noise-subtracted signal pixels
    (invalid if ``<= MIN_SCALER``); scaler = ``median(raw) / raw``, 1e-9 if invalid.

    Parameters
    ----------
    vol : dask.array.Array
        Cropped (and flipped) channel volume, shape (Z, Y, X).
    background_length : int
        Number of trailing x columns used for each row's noise floor.
    threshold_multiplier : float
        Signal threshold, relative to the median noise.
    x_stride : int, default=X_STRIDE
        Every ``x_stride``-th x column feeds the row median.
    column_mask_fraction : float, optional
        If given, use the same columns for every row (see ``keep_columns``).
        None thresholds pixel by pixel.
    return_signal : bool, default=False
        Also return the raw (noise-subtracted) signal of every row.

    Returns
    -------
    noise_map : numpy.ndarray
        Background noise per (z, y) row, shape (Z, Y).
    scaler_map : numpy.ndarray
        Multiplier per (z, y) row, shape (Z, Y). Rows without usable signal
        are 1e-9.
    signal_map : numpy.ndarray
        Only if ``return_signal``: median noise-subtracted signal per row (the
        brightness of the tissue there), NaN for unusable rows.
    """
    vol = vol.astype(np.float32)
    noise_map = compute_noise_map(vol, background_length)

    threshold = float(np.median(noise_map))
    if column_mask_fraction is not None:
        raw = np.asarray(vol[:, :, ::x_stride].compute(), dtype=np.float32)
        keep = keep_columns(raw, threshold * threshold_multiplier, column_mask_fraction)
        print(
            f"  columns used for every row: {int(keep.sum())} of {keep.size}",
            flush=True,
        )
        denoised = np.where(
            np.isfinite(raw), np.clip(raw - noise_map[:, :, None], 0, None), np.nan
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            raw_scaler = (
                np.nanmedian(denoised[:, :, keep], axis=2)
                if keep.any()
                else np.full(noise_map.shape, np.nan)
            )
    else:
        denoised = subtract_noise(vol, noise_map)
        signal = da.where(
            (vol >= threshold * threshold_multiplier) & da.isfinite(vol),
            denoised,
            np.nan,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            raw_scaler = np.asarray(
                da.nanmedian(signal[:, :, ::x_stride], axis=2).compute()
            )

    # a row whose median signal is ~0 is as unusable as one with no data
    raw_scaler = np.where(
        np.isfinite(raw_scaler) & (raw_scaler > MIN_SCALER), raw_scaler, np.nan
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        target = np.nanmedian(raw_scaler)
    if not np.isfinite(target) or target == 0:
        target = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        reciprocal = 1.0 / (raw_scaler / target)
    scaler_map = np.nan_to_num(reciprocal, nan=1e-9)
    if return_signal:
        return noise_map, scaler_map, raw_scaler
    return noise_map, scaler_map


def weighted_nanmedian(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted median along axis 0, ignoring NaN values and zero weights.

    Parameters
    ----------
    values, weights : numpy.ndarray
        Same shape (n, ...). A value that is NaN, or has a weight that is not a
        positive finite number, does not count.

    Returns
    -------
    numpy.ndarray
        Shape ``values.shape[1:]``; NaN where nothing counts. The lower of the two
        middle values is taken when the weights split exactly in half.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    weights = np.where(ok, weights, 0.0)
    order = np.argsort(np.where(ok, values, np.inf), axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    cumulative = np.cumsum(np.take_along_axis(weights, order, axis=0), axis=0)
    total = cumulative[-1]
    pick = (cumulative >= total / 2.0).argmax(axis=0)
    median = np.take_along_axis(sorted_values, pick[None], axis=0)[0]
    return np.where(total > 0, median, np.nan)


def correction_paths(corrections_dir: str, channel: str) -> Dict[str, str]:
    """Locate the correction TIFFs of a channel.

    Parameters
    ----------
    corrections_dir : str
        Folder written by ``create_corrections``.
    channel : str
        Channel name.

    Returns
    -------
    dict of str to str
        Paths under the keys ``"noise"`` and ``"scaler"``.
    """
    folder = os.path.join(corrections_dir, channel)
    return {
        "noise": os.path.join(folder, f"{channel}_alt_zy_noise.tiff"),
        "scaler": os.path.join(folder, f"{channel}_alt_zy_scaler.tiff"),
    }


def load_corrections(
    corrections_dir: str, channel: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the noise and scaler maps made by ``create_corrections``.

    Parameters
    ----------
    corrections_dir : str
        Folder written by ``create_corrections``.
    channel : str
        Channel name.

    Returns
    -------
    tuple of numpy.ndarray
        Noise map and scaler map, each (Z, Y).

    Raises
    ------
    FileNotFoundError
        If a map is missing.
    """
    maps = []
    for path in correction_paths(corrections_dir, channel).values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing correction file: {path}")
        arr = tifffile.imread(path).astype(np.float32)
        maps.append(arr)
    return maps[0], maps[1]


def sheared_shape(
    shape: Tuple[int, int, int], shear_x: float, shear_z: float
) -> Tuple[int, int, int]:
    """Shape of a chunk after the x-by-z and z-by-y shears."""
    sz, sy, sx = shape
    return (
        sz + int(math.ceil(shear_z * (sy - 1))),
        sy,
        sx + int(math.ceil(abs(shear_x) * (sz - 1))),
    )


def x_pad(shear_x: float, z_size: int) -> int:
    """Shift of x that keeps a negative ``shear_x`` inside the array (else 0)."""
    return int(math.ceil(-shear_x * (z_size - 1))) if shear_x < 0 else 0


def shear_volume(vol: da.Array, shear_x: float, shear_z: float) -> da.Array:
    """Lazily shear a chunk (nearest neighbour).

    ``x' = x + shear_x * z + x_pad`` and ``z' = z + shear_z * y``, in the unsheared
    coordinates; ``shear_x`` may be negative.

    Parameters
    ----------
    vol : dask.array.Array
        Chunk, shape (Z, Y, X).
    shear_x, shear_z : float
        See ``sheared_shape``.

    Returns
    -------
    dask.array.Array
        Sheared array of shape ``sheared_shape(vol.shape, ...)``; ``vol``
        itself if both shears are 0.
    """
    out_shape = sheared_shape(vol.shape, shear_x, shear_z)
    if out_shape == tuple(vol.shape):
        return vol
    forward = np.array([[1, shear_z, 0], [0, 1, 0], [shear_x, 0, 1]], dtype=float)
    inverse = np.linalg.inv(forward)
    shift = np.array([0.0, 0.0, float(x_pad(shear_x, vol.shape[0]))])
    return affine_transform(
        vol,
        matrix=inverse,
        offset=-inverse @ shift,
        order=0,
        mode="constant",
        cval=0.0,
        output_shape=out_shape,
        output_chunks=vol.chunksize,
    )