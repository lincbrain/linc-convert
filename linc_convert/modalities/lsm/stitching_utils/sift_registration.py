"""Register two channels in the z-y plane with SIFT keypoints and RANSAC.

The two channels are compared on "slabs": z-y images made by a max projection over a
few x planes, spread along x. SIFT keypoints are matched per slab, the matches of all
slabs are pooled, and ONE RANSAC + least-squares fit gives the transform of the whole
chunk. Points are (z, y) and the transform maps the moving channel onto the
reference: ``p_ref = A @ p_mov + t``.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

# minimum number of point pairs that define each model
MIN_POINTS = {
    "translation": 1,
    "rigid": 2,
    "similarity": 2,
    "scale_translation": 2,
    "scale_rotation_translation": 3,
    "affine": 3,
}
MODELS = tuple(MIN_POINTS)


class RegistrationFailed(Exception):
    """No transform could be found (no SIFT matches, or no RANSAC consensus)."""


def normalise(img: np.ndarray, lo: float = 0.5, hi: float = 99.8) -> np.ndarray:
    """Scale an image to [0, 1] between two percentiles."""
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)


def dog_image(img: np.ndarray, sigma: float = 1.8) -> np.ndarray:
    """Difference of Gaussians of a normalised image (spot-level structure)."""
    im = normalise(img)
    return ndi.gaussian_filter(im, sigma) - ndi.gaussian_filter(im, sigma * 2**0.5)


def ncc(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Normalised cross-correlation of two images (inside ``mask`` if given)."""
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def rotation(theta: float) -> np.ndarray:
    """2 x 2 rotation matrix ``[[cos, -sin], [sin, cos]]``."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def decompose(matrix: np.ndarray) -> Tuple[float, float, float, float]:
    """Split ``A ~ R(theta) diag(s_z, s_y)`` (plus shear).

    Returns
    -------
    theta, scale_z, scale_y, shear : float
        Rotation in radians, the two scales and the residual shear.
    """
    theta = np.arctan2(matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1])
    s = rotation(theta).T @ matrix
    return (
        float(theta),
        float(s[0, 0]),
        float(s[1, 1]),
        float(0.5 * (s[0, 1] + s[1, 0])),
    )


def _plausible(matrix: np.ndarray, max_scale_dev: float, max_rot: float) -> bool:
    """Check that the scales are near 1 and the rotation is small."""
    theta, sz, sy, _ = decompose(matrix)
    return (
        abs(sz - 1) <= max_scale_dev
        and abs(sy - 1) <= max_scale_dev
        and (abs(theta) <= max_rot)
    )


def _umeyama(
    src: np.ndarray, dst: np.ndarray, w: np.ndarray, with_scale: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares rotation (+ uniform scale) and translation."""
    wn = w / w.sum()
    ms, md = wn @ src, wn @ dst
    s, d = src - ms, dst - md
    u, sv, vt = np.linalg.svd((d * wn[:, None]).T @ s)
    sign = np.sign(np.linalg.det(u @ vt))
    e = np.diag([1.0, sign])
    rot = u @ e @ vt
    c = (sv * np.diag(e)).sum() / (wn @ (s**2).sum(1)) if with_scale else 1.0
    matrix = c * rot
    return matrix, md - matrix @ ms


def _fit_scale_rotation_translation(
    src: np.ndarray, dst: np.ndarray, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit ``A = R(theta) diag(s_z, s_y)`` (Gauss-Newton on centred points)."""
    from scipy.optimize import least_squares

    start = fit("affine", src, dst, w)[0] if len(src) >= 3 else np.eye(2)
    theta, sz, sy, _ = decompose(start)
    wn = w / w.sum()
    ms, md = wn @ src, wn @ dst
    s, d, sw = src - ms, dst - md, np.sqrt(w)[:, None]

    def residual(q: np.ndarray) -> np.ndarray:
        matrix = rotation(q[0]) @ np.diag([q[1], q[2]])
        return ((s @ matrix.T + q[3:5] - d) * sw).ravel()

    method = "lm" if len(src) >= 3 else "trf"
    q = least_squares(residual, [theta, sz, sy, 0.0, 0.0], method=method).x
    matrix = rotation(q[0]) @ np.diag([q[1], q[2]])
    return matrix, md + q[3:5] - matrix @ ms


def fit(
    model: str, src: np.ndarray, dst: np.ndarray, w: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares fit of ``dst = A src + t`` for one of ``MODELS``.

    Parameters
    ----------
    model : str
        One of ``MODELS``.
    src, dst : numpy.ndarray
        Point pairs, shape (n, 2).
    w : numpy.ndarray, optional
        Weight per pair (default 1).

    Returns
    -------
    matrix, translation : numpy.ndarray
        2 x 2 and length 2.
    """
    w = np.ones(len(src)) if w is None else np.asarray(w, dtype=float)
    sw = np.sqrt(w)[:, None]
    if model == "translation":
        return np.eye(2), ((dst - src) * w[:, None]).sum(0) / w.sum()
    if model == "rigid":
        return _umeyama(src, dst, w, False)
    if model == "similarity":
        return _umeyama(src, dst, w, True)
    if model == "scale_rotation_translation":
        return _fit_scale_rotation_translation(src, dst, w)
    if model == "scale_translation":
        matrix, t = np.eye(2), np.zeros(2)
        for k in range(2):
            a = np.stack([src[:, k], np.ones(len(src))], 1) * sw
            (scale, shift), *_ = np.linalg.lstsq(a, dst[:, k] * sw[:, 0], rcond=None)
            matrix[k, k], t[k] = scale, shift
        return matrix, t
    if model == "affine":
        a = np.hstack([src, np.ones((len(src), 1))]) * sw
        p, *_ = np.linalg.lstsq(a, dst * sw, rcond=None)
        return p[:2].T, p[2]
    raise ValueError(f"model must be one of {MODELS}, got {model!r}")


def apply(matrix: np.ndarray, t: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``points @ A.T + t``."""
    return points @ matrix.T + t


def _fit_sample(
    model: str, src: np.ndarray, dst: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast fit of one RANSAC sample (scale_rotation_translation: projected affine)."""
    if model != "scale_rotation_translation":
        return fit(model, src, dst)
    theta, sz, sy, _ = decompose(fit("affine", src, dst)[0])
    matrix = rotation(theta) @ np.diag([sz, sy])
    return matrix, (dst - src @ matrix.T).mean(0)


def ransac(
    model: str,
    src: np.ndarray,
    dst: np.ndarray,
    epsilon: float,
    iterations: int,
    min_inlier_ratio: float,
    min_inliers: int,
    max_rotation_deg: float,
    max_scale_dev: float = 0.1,
    seed: int = 0,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """RANSAC, then a least-squares fit on the inliers until the set is stable.

    Samples whose scale is more than ``max_scale_dev`` from 1 or whose rotation is
    above ``max_rotation_deg`` are rejected.

    Returns
    -------
    tuple or None
        ``(matrix, translation, inlier mask)``; None if there is no consensus.
    """
    rng = np.random.default_rng(seed)
    n_min, max_rot = MIN_POINTS[model], np.deg2rad(max_rotation_deg)
    if len(src) < max(n_min, min_inliers):
        return None
    best = None
    for _ in range(iterations):
        idx = rng.choice(len(src), n_min, replace=False)
        try:
            matrix, t = _fit_sample(model, src[idx], dst[idx])
        except (np.linalg.LinAlgError, ValueError):
            continue
        if not np.all(np.isfinite(matrix)):
            continue
        if not _plausible(matrix, max_scale_dev, max_rot):
            continue
        inl = np.linalg.norm(apply(matrix, t, src) - dst, axis=1) < epsilon
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < min_inliers or best.mean() < min_inlier_ratio:
        return None
    for _ in range(20):
        matrix, t = fit(model, src[best], dst[best])
        new = np.linalg.norm(apply(matrix, t, src) - dst, axis=1) < epsilon
        if (new == best).all():
            break
        best = new
    return matrix, t, best


def sift_register(
    reference: Sequence[np.ndarray],
    moving: Sequence[np.ndarray],
    model: str = "scale_rotation_translation",
    epsilon: float = 5.0,
    iterations: int = 10000,
    min_inliers: int = 10,
    max_rotation_deg: float = 3.0,
    translation_bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Find ``p_ref = A p_mov + t`` from SIFT matches pooled over all slabs.

    Each image is normalised to [0, 1] (0.5 / 99.8 percentiles); keypoints are
    ``skimage.feature.SIFT`` (defaults, ``upsampling=1``), matched with ratio 0.8 and
    cross-check; RANSAC uses an inlier distance of ``min(epsilon, 3)`` pixels.

    Parameters
    ----------
    reference, moving : sequence of numpy.ndarray
        z-y slabs of the two channels, same shape per pair.
    model : str, default="scale_rotation_translation"
        One of ``MODELS``.
    epsilon : float, default=5.0
        RANSAC inlier distance in pixels (at most 3 is used).
    iterations : int, default=10000
        RANSAC iterations.
    min_inliers : int, default=10
        Fewest inliers accepted.
    max_rotation_deg : float, default=3.0
        Largest rotation accepted.
    translation_bounds : tuple of (lower, upper), optional
        Each a (z, y) pair. Matches whose displacement ``p_ref - p_mov`` lies outside
        these bounds are dropped before RANSAC (it keeps static structure that sits at
        the same pixel in every chunk, e.g. fixed camera / illumination patterns, from
        winning).

    Returns
    -------
    matrix, translation : numpy.ndarray
        2 x 2 and length 2, in the pixel coordinates of the slabs.
    info : dict
        ``matches``, ``inliers`` and ``rms_px`` (of the inliers).

    Raises
    ------
    RegistrationFailed
        If there are no matches or no RANSAC consensus.
    """
    # skimage loads its submodules lazily, which pylint cannot follow
    from skimage.feature import (  # pylint: disable=no-name-in-module
        SIFT,
        match_descriptors,
    )

    src: List[np.ndarray] = []
    dst: List[np.ndarray] = []
    for ref, mov in zip(reference, moving):
        try:
            sift_ref, sift_mov = SIFT(upsampling=1), SIFT(upsampling=1)
            sift_ref.detect_and_extract(normalise(ref))
            sift_mov.detect_and_extract(normalise(mov))
        except RuntimeError:  # too few keypoints in this slab
            continue
        pairs = match_descriptors(
            sift_ref.descriptors, sift_mov.descriptors, max_ratio=0.8, cross_check=True
        )
        if len(pairs):
            dst.append(sift_ref.keypoints[pairs[:, 0]].astype(float))
            src.append(sift_mov.keypoints[pairs[:, 1]].astype(float))
    if not src:
        raise RegistrationFailed("no SIFT matches")
    src_pts, dst_pts = np.concatenate(src), np.concatenate(dst)
    n_all = len(src_pts)
    if translation_bounds is not None:
        disp = dst_pts - src_pts
        lo, hi = (np.asarray(b, dtype=float) for b in translation_bounds)
        keep = np.all((disp >= lo) & (disp <= hi), axis=1)
        src_pts, dst_pts = src_pts[keep], dst_pts[keep]
        if len(src_pts) < min_inliers:
            raise RegistrationFailed(
                f"only {len(src_pts)} of {n_all} SIFT matches lie in the allowed "
                "shift range"
            )
    found = ransac(
        model,
        src_pts,
        dst_pts,
        min(epsilon, 3.0),
        iterations,
        0.05,
        min_inliers,
        max_rotation_deg,
    )
    if found is None:
        raise RegistrationFailed(
            f"RANSAC found no consensus among {len(src_pts)} SIFT matches"
            + (f" ({n_all} before the shift range)" if len(src_pts) != n_all else "")
        )
    matrix, t, inl = found
    res = np.linalg.norm(apply(matrix, t, src_pts[inl]) - dst_pts[inl], axis=1)
    info = {
        "matches": int(len(src_pts)),
        "inliers": int(inl.sum()),
        "rms_px": float(np.sqrt((res**2).mean())),
    }
    return matrix, t, info


def warp(
    img: np.ndarray, matrix: np.ndarray, t: np.ndarray, shape: Tuple[int, int]
) -> np.ndarray:
    """Resample ``img`` into the reference frame: ``out(p) = img(A^-1 (p - t))``."""
    inv = np.linalg.inv(matrix)
    return ndi.affine_transform(
        img, inv, offset=-inv @ t, output_shape=shape, order=1, cval=0.0
    )


def heldout_ncc(
    matrix: np.ndarray,
    t: np.ndarray,
    reference: Sequence[np.ndarray],
    moving: Sequence[np.ndarray],
    margin: int = 12,
) -> float:
    """Mean NCC of the difference-of-Gaussian images after the transform.

    Used on slabs that were NOT used for the fit (the slabs alternate), so it scores
    the transform on data it has not seen. A region ``margin`` pixels from the border
    is ignored.
    """
    scores = []
    for ref, mov in zip(reference, moving):
        mask = np.zeros(ref.shape, dtype=bool)
        mask[margin:-margin, margin:-margin] = True
        scores.append(
            ncc(dog_image(ref), warp(dog_image(mov), matrix, t, ref.shape), mask)
        )
    return float(np.nanmean(scores))


def to_full_resolution(
    matrix: np.ndarray, t_region: np.ndarray, origin: np.ndarray, layer: int
) -> np.ndarray:
    """Region transform at ``layer`` -> translation in full-resolution voxels.

    The region starts at ``origin`` (z, y) of the split frame in both channels:
    ``p_ref = A p_mov + t + (I - A) origin``. A voxel of the layer ``f = 2**layer``
    is at ``f p + (f - 1) / 2`` in full resolution.
    """
    f = 2.0**layer
    t_frame = t_region + (np.eye(2) - matrix) @ origin
    return f * t_frame + (np.eye(2) - matrix) @ np.full(2, (f - 1) / 2.0)