"""Per-row zy multipliers from tissue percentiles, at a given background offset.

Per row (a line of x values) of a tile this module keeps the background ``b`` (median
of the trailing background columns), several percentiles ``q`` of the raw values of
the row's tissue pixels (raw value >= ``median(b) * threshold_multiplier``) and the
row's tissue fraction ``w``.

A corrected row is ``(value - (b - offset)) * m`` with a given ``offset`` (the same
for every row) and one multiplier ``m`` per (z, y) shared by every tile. With
``a = max(q - b + offset, 0)`` the model is ``a[c, p, z, y] = T[c, p] *
g[z, y]`` with ``g = 1 / m``: the corrected percentile ``T`` is the same for all rows
of a tile. ``g`` and ``T`` come from alternating closed-form updates minimising the
weighted squared residual, and ``m`` is scaled to a median of 1. Percentile levels
that disagree with the others about the multipliers are left out.
"""

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import dask.array as da
import numpy as np

from linc_convert.modalities.lsm.stitching_utils.corrections import (
    MIN_SCALER,
    compute_noise_map,
    keep_columns,
)

BLOCK_ELEMENTS = 2 * 10**7  # values read at a time while measuring percentiles
LOW_FRACTION = 0.5  # values below this share of the typical low level skip the test
ALS_ITERATIONS = 6  # alternating updates of the row multipliers and tile levels


@dataclass
class PercentileSettings:
    """Settings of the percentile fit.

    Parameters
    ----------
    percentiles : tuple of float
        Two or more increasing percentiles (0-100) of the tissue pixels of each row.
    max_columns : int
        At most this many x columns (evenly strided) are read per row.
    min_pixels : int
        A row needs at least this many tissue pixels among them.
    column_mask_fraction : float, optional
        If given, every row of a tile is measured on the same x columns (see
        ``corrections.keep_columns``). None: judge every pixel on its own, with
        percentile ranks adjusted for the tile's tissue fraction.
    exclude_outlier_levels : bool
        Leave out percentile levels that disagree with the others (see
        ``outlier_levels``).
    outlier_k : float
        A level is an outlier if its residual is more than this many robust standard
        deviations above the median residual, at least twice it and above 0.01.
    min_levels : int
        Outlier exclusion never leaves fewer levels than this.
    """

    percentiles: Tuple[float, ...] = (30.0, 70.0)
    max_columns: int = 512
    min_pixels: int = 8
    column_mask_fraction: Optional[float] = None
    exclude_outlier_levels: bool = True
    outlier_k: float = 4.0
    min_levels: int = 5

    def levels(self) -> Tuple[float, ...]:
        """The percentiles used, checked to be increasing within 0-100."""
        levels = tuple(self.percentiles)
        if (
            len(levels) < 2
            or list(levels) != sorted(set(levels))
            or not 0 <= levels[0]
            or not levels[-1] <= 100
        ):
            raise ValueError(
                "percentiles must be at least two distinct values in "
                f"increasing order within 0-100, got {levels}"
            )
        return levels


@dataclass
class TileStats:
    """Per-row measurements of one tile and channel.

    ``noise_map`` is (Z, Y); ``percentiles`` is (K, Z, Y), raw values per percentile
    (NaN where the row has too few tissue pixels); ``weight`` is (Z, Y), the tissue
    fraction (0 where the percentiles are NaN).
    """

    noise_map: np.ndarray
    percentiles: np.ndarray
    weight: np.ndarray
    tissue_fraction: float
    columns_kept: int = 0
    columns_total: int = 0


@dataclass
class PercentileFit:
    """Result of ``fit_multipliers``.

    ``multiplier`` is (Z, Y), NaN where no tile has tissue in the row;
    ``rows_used`` counts, per tile, the rows used and ``rows_total`` all rows;
    ``levels`` are the percentiles, ``excluded_levels`` those left out and
    ``level_residuals`` the residual of each level.
    """

    multiplier: np.ndarray
    rows_used: List[int] = field(default_factory=list)
    rows_total: int = 0
    levels: List[float] = field(default_factory=list)
    excluded_levels: List[float] = field(default_factory=list)
    level_residuals: List[float] = field(default_factory=list)


def sample_tile(
    vol: da.Array,
    background_length: int,
    threshold_multiplier: float,
    settings: PercentileSettings,
) -> TileStats:
    """Measure background, tissue percentiles and tissue fraction of every row.

    Without ``column_mask_fraction`` the p-th percentile is taken at the same overall
    rank ``1 - f * (1 - p / 100)`` in every row, where ``f`` is the tile's typical
    tissue fraction, so that a row's gain scales its percentiles exactly. With it,
    all rows use the same columns and the percentiles are plain percentiles of them.

    Parameters
    ----------
    vol : dask.array.Array
        Cropped (and flipped) channel volume, shape (Z, Y, X).
    background_length : int
        Trailing x columns used for each row's background (left out of the
        percentiles).
    threshold_multiplier : float
        A pixel is tissue if its raw value is at least
        ``median(noise_map) * threshold_multiplier``.
    settings : PercentileSettings
        Fit settings.

    Returns
    -------
    TileStats
        Percentiles are NaN for a row whose percentile is not tissue or that has
        fewer than ``min_pixels`` tissue pixels.
    """
    vol = vol.astype(np.float32)
    n_z, n_y, n_x = vol.shape
    noise_map = compute_noise_map(vol, background_length)
    threshold = float(np.median(noise_map)) * threshold_multiplier
    usable = max(n_x - background_length, 1)
    step = max(1, int(np.ceil(usable / settings.max_columns)))
    columns = vol[:, :, :usable:step]
    n_cols = columns.shape[2]
    levels = settings.levels()
    percentiles = np.full((len(levels), n_z, n_y), np.nan, dtype=np.float32)
    weight = np.zeros((n_z, n_y), dtype=np.float32)

    if settings.column_mask_fraction is not None:
        allcols = np.asarray(columns.compute(), dtype=np.float32)
        keep = keep_columns(allcols, threshold, settings.column_mask_fraction)
        n_keep = int(keep.sum())
        if n_keep < settings.min_pixels:
            return TileStats(noise_map, percentiles, weight, 0.0, n_keep, n_cols)
        kept = np.ascontiguousarray(allcols[:, :, keep])
        del allcols
        per_slab = max(1, BLOCK_ELEMENTS // max(1, n_y * n_keep))
        for z0 in range(0, n_z, per_slab):
            z1 = min(z0 + per_slab, n_z)
            block = kept[z0:z1]
            count = (np.isfinite(block) & (block >= threshold)).sum(axis=2)
            values = np.quantile(block, np.array(levels) / 100.0, axis=2).astype(
                np.float32
            )
            good = (count >= settings.min_pixels) & np.all(values >= threshold, axis=0)
            percentiles[:, z0:z1] = np.where(good[None], values, np.nan)
            weight[z0:z1] = np.where(good, count / n_keep, 0.0)
        return TileStats(
            noise_map, percentiles, weight, n_keep / n_cols, n_keep, n_cols
        )

    # the tile's typical tissue fraction, from a thin subsample of the rows
    coarse = np.asarray(columns[::8, ::8].compute(), dtype=np.float32)
    per_row = (coarse >= threshold).mean(axis=2)
    present = per_row[per_row >= 0.02]
    if present.size == 0:
        return TileStats(noise_map, percentiles, weight, 0.0)
    fraction = float(np.clip(np.median(present), 0.02, 0.98))
    ranks = 1.0 - fraction * (1.0 - np.array(levels) / 100.0)

    per_slab = max(1, BLOCK_ELEMENTS // max(1, n_y * n_cols))
    for z0 in range(0, n_z, per_slab):
        z1 = min(z0 + per_slab, n_z)
        block = np.asarray(columns[z0:z1].compute(), dtype=np.float32)
        count = (np.isfinite(block) & (block >= threshold)).sum(axis=2)
        values = np.quantile(block, ranks, axis=2).astype(np.float32)
        good = (count >= settings.min_pixels) & np.all(values >= threshold, axis=0)
        percentiles[:, z0:z1] = np.where(good[None], values, np.nan)
        weight[z0:z1] = np.where(good, count / n_cols, 0.0)
    return TileStats(noise_map, percentiles, weight, fraction)


def _stack(tiles: List[TileStats]) -> Tuple[np.ndarray, np.ndarray]:
    """Stack ``q - b`` as (C, K, Z, Y) and the weights as (C, Z, Y)."""
    lines = np.stack([t.percentiles - t.noise_map[None] for t in tiles])
    weights = np.stack([t.weight for t in tiles])
    return lines.astype(np.float32), weights.astype(np.float32)


def _solve(
    lines: np.ndarray,
    weights: np.ndarray,
    offset: float,
    iterations: int = ALS_ITERATIONS,
) -> np.ndarray:
    """Fit the multipliers and tile levels.

    The model is ``a * m = T`` with ``a = q - b + offset`` (``T`` per tile and
    percentile,
    ``m`` per row), fitted by alternating least squares on the relative residual
    ``a * m / T - 1`` with ``m`` scaled to median 1.

    Parameters
    ----------
    lines : numpy.ndarray
        ``q - b`` of shape (C, K, Z, Y), NaN where the row has no tissue.
    weights : numpy.ndarray
        Weight of every value (C, K, Z, Y): the row's tissue fraction, 0 for values
        left out. Values must be positive after adding ``offset``.
    offset : float
        The background offset.
    iterations : int
        Alternating least-squares updates.

    Returns
    -------
    numpy.ndarray
        ``m`` (Z, Y), median 1 over the rows used; NaN where no value is used (all
        NaN if a tile has no values or a value is not positive).
    """
    n_z, n_y = weights.shape[2:]
    nan_m = np.full((n_z, n_y), np.nan, dtype=np.float32)
    used = np.isfinite(lines) & (weights > 0)
    w = np.where(used, weights, 0.0).astype(np.float32)
    a = np.where(used, lines + np.float32(offset), 1.0).astype(np.float32)
    if np.any(a[used] <= 0) or not np.all(w.sum(axis=(1, 2, 3)) > 0):
        return nan_m
    rows = w.sum(axis=(0, 1)) > 0
    m = np.ones((n_z, n_y), dtype=np.float32)
    target = (w * a).sum(axis=(2, 3)) / np.maximum(w.sum(axis=(2, 3)), 1e-12)
    target = np.where(w.sum(axis=(2, 3)) > 0, target, target[target > 0].mean())
    for _ in range(iterations):
        ratio = a / target[:, :, None, None]
        num = (w * ratio).sum(axis=(0, 1))
        den = (w * ratio * ratio).sum(axis=(0, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(den > 0, num / den, 1.0).astype(np.float32)
        median = float(np.median(m[rows]))
        if not median > 0:
            return nan_m
        m = m / median
        wm = w * m
        target = (wm * a).sum(axis=(2, 3)) / np.maximum(w.sum(axis=(2, 3)), 1e-12)
        target = np.where(w.sum(axis=(2, 3)) > 0, target, target[target > 0].mean())
    return np.where(rows, m, np.nan).astype(np.float32)


def level_residuals(
    lines: np.ndarray, weights: np.ndarray, offset: float, multiplier: np.ndarray
) -> np.ndarray:
    """Weighted mean ``|a * m / T - 1|`` of every percentile level, shape (K,).

    ``a = q - b + offset``; ``T`` is the weighted tile level for the given
    multipliers. A level that does not follow the multipliers of the others (for
    example one that still contains background) has a large value; NaN without weight.
    """
    used = np.isfinite(lines) & (weights > 0)
    w = np.where(used, weights, 0.0).astype(np.float64)
    a = np.where(used, lines + offset, 1.0).astype(np.float64)
    m = np.where(np.isfinite(multiplier), multiplier, 1.0).astype(np.float64)
    wm = w * m[None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        target = (wm * a).sum(axis=(2, 3)) / w.sum(axis=(2, 3))
        resid = np.abs(a * m[None, None] / target[:, :, None, None] - 1.0)
        out = (w * resid).sum(axis=(0, 2, 3)) / w.sum(axis=(0, 2, 3))
    return out


def outlier_levels(
    lines: np.ndarray,
    weights: np.ndarray,
    offset: float,
    k: float = 4.0,
    min_levels: int = 5,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Find percentile levels that disagree with the others about the multipliers.

    Each active level's residual (``level_residuals``) is measured with multipliers
    fitted on the other levels. The worst level is dropped if it is more than ``k``
    robust standard deviations (1.4826 * MAD) above the median residual, at least twice
    it and above 0.01; this repeats until nothing is flagged or ``min_levels`` remain.

    Parameters
    ----------
    lines : numpy.ndarray
        ``q - b`` (C, K, Z, Y).
    weights : numpy.ndarray
        Weight per value (C, K, Z, Y).
    offset : float
        The background offset.
    k : float, default=4.0
        Robust standard deviations above the median residual.
    min_levels : int, default=5
        Never leave fewer levels than this.

    Returns
    -------
    excluded : list of int
        Indices of the excluded levels.
    weights : numpy.ndarray
        The weights with those levels set to 0.
    residuals : numpy.ndarray
        Residual of every level (an excluded level keeps the value it had when
        it was dropped).
    """
    weights = weights.copy()
    active = [i for i in range(lines.shape[1]) if (weights[:, i] > 0).any()]
    excluded: List[int] = []
    shown = np.full(lines.shape[1], np.nan)
    while True:
        # residual of each level with the multipliers fitted WITHOUT it
        res = np.full(lines.shape[1], np.nan)
        for i in active:
            w_i = weights.copy()
            w_i[:, i] = 0.0
            m = _solve(lines, w_i, offset)
            only = np.zeros_like(weights)
            only[:, i] = weights[:, i]
            res[i] = level_residuals(lines, only, offset, m)[i]
        for i in active:
            shown[i] = res[i]
        if len(active) <= min_levels:
            break
        r = res[active]
        if not np.isfinite(r).any():
            # no level has a residual: nothing to compare
            break
        med = float(np.nanmedian(r))
        mad = float(np.nanmedian(np.abs(r - med)))
        worst = active[int(np.nanargmax(r))]
        if not (
            res[worst] > med + k * 1.4826 * mad
            and res[worst] > 2.0 * med
            and res[worst] > 0.01
        ):
            break
        excluded.append(worst)
        active.remove(worst)
        weights[:, worst] = 0.0
    return excluded, weights, shown


def fit_multipliers(
    tiles: List[TileStats],
    settings: Optional[PercentileSettings] = None,
    offset: float = 0.0,
) -> PercentileFit:
    """Fit the (z, y) multipliers of one channel at a given background offset.

    Parameters
    ----------
    tiles : list of TileStats
        The reference tiles of one channel.
    settings : PercentileSettings, optional
        Fit settings.
    offset : float, default=0.0
        Background offset: a positive value subtracts less background.

    Returns
    -------
    PercentileFit
        The multipliers (NaN everywhere if no row has tissue) and which percentile
        levels were left out.
    """
    settings = settings or PercentileSettings()
    lines, tissue = _stack(tiles)
    n_tiles = len(tiles)
    _, n_z, n_y = tissue.shape
    nan_m = np.full((n_z, n_y), np.nan, dtype=np.float32)

    valid_high = lines[:, -1][tissue > 0]
    typical = float(np.median(valid_high)) if valid_high.size else float("nan")
    if not np.isfinite(typical) or typical <= 0:
        return PercentileFit(nan_m)
    valid_low = lines[:, 0][tissue > 0]
    limit = LOW_FRACTION * float(np.median(valid_low))
    if not limit > 0:
        return PercentileFit(nan_m)
    # values far below the typical low level are left out of the outlier test
    weights = np.where(lines > limit, tissue[:, None], 0.0).astype(np.float32)

    excluded: List[int] = []
    shown = np.full(lines.shape[1], np.nan)
    if settings.exclude_outlier_levels:
        excluded, weights, shown = outlier_levels(
            lines, weights, offset, settings.outlier_k, settings.min_levels
        )

    final_weights = np.where(lines + offset > MIN_SCALER, tissue[:, None], 0.0)
    if excluded:
        final_weights[:, excluded] = 0.0
    multiplier = _solve(lines, final_weights.astype(np.float32), offset)
    rows_used = [int((final_weights[i].min(axis=0) > 0).sum()) for i in range(n_tiles)]
    levels = settings.levels()
    return PercentileFit(
        multiplier,
        rows_used,
        n_z * n_y,
        list(levels),
        [float(levels[i]) for i in excluded],
        [float(v) for v in shown],
    )


def multiplier_to_scaler(multiplier: np.ndarray) -> np.ndarray:
    """Scaler map for the correction TIFF: the multiplier, 1e-9 where invalid."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ok = np.isfinite(multiplier) & (multiplier > 0)
    return np.where(ok, multiplier, 1e-9).astype(np.float32)
