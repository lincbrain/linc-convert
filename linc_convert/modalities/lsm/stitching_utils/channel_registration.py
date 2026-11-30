"""Registration of a channel to a reference channel, folded into the skew shear.

Note: channel registration is still in development and does not work yet.

The channel is split (its ``splitCrop`` y range) and flipped like its camera, and its
brightness correction is applied in its own frame. ONE affine resample then takes it
to the reference channel's stitching-cropped frame and shears it (skew, and z by y)::

    forward:  q = S (A p + t - o) + pad
    sampling: p = A^-1 (S^-1 (q - pad) + o - t)

``p`` is a voxel (z, y, x) of the channel's split, flipped, corrected chunk; ``A`` and
``t`` are the channel -> reference registration; ``o`` is the corner of the
reference's stitching crop in the reference's split, flipped frame; ``S`` is the shear
of ``shear_volume``; ``pad`` shifts z so that a negative z shear starts at 0; ``q`` is
a voxel of the sheared chunk. All arrays are in (z, y, x) order.
"""

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import dask.array as da
import numpy as np
import scipy.ndimage
import yaml
from dask_image.ndinterp import affine_transform

from linc_convert.modalities.lsm.stitching_utils.corrections import x_pad


@dataclass
class ChannelRegistration:
    """Registration of one channel to the reference channel, at one pyramid layer.

    Attributes
    ----------
    matrix : numpy.ndarray
        ``A``, 3 x 3, channel -> reference, (z, y, x) order.
    translation : numpy.ndarray
        ``t``, length 3, in voxels of the layer.
    origin : tuple of float
        ``o``: corner (z, y, 0) of the reference stitching crop in the reference's
        split, flipped frame, in voxels of the layer.
    order : int
        Interpolation order of the data (0 nearest, 1 linear).
    """

    matrix: np.ndarray
    translation: np.ndarray
    origin: Tuple[float, float, float]
    order: int = 1

    @property
    def is_identity(self) -> bool:
        """True if the matrix is the identity and the translation is whole voxels."""
        return bool(
            np.allclose(self.matrix, np.eye(3))
            and np.allclose(self.translation, np.round(self.translation))
        )


def load_channel_registration(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read ``A`` and ``t`` (channel -> reference, (z, y, x), full-resolution voxels).

    The YAML holds ``affine`` (4 x 4, last row 0 0 0 1) or ``matrix`` (3 x 3) and
    ``translation`` (3 values).

    Parameters
    ----------
    path : str
        YAML file.

    Returns
    -------
    matrix : numpy.ndarray
        3 x 3.
    translation : numpy.ndarray
        Length 3.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the content is not one of the formats above, has non-finite values, or
        is (nearly) singular.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Channel registration file not found: {path}")
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    try:
        if "affine" in data:
            full = np.asarray(data["affine"], dtype=float)
            if full.shape != (4, 4):
                raise ValueError(f"affine must be 4 x 4, got {full.shape}")
            if not np.allclose(full[3], [0, 0, 0, 1]):
                raise ValueError("the last row of affine must be 0 0 0 1")
            matrix, translation = full[:3, :3], full[:3, 3]
        elif "matrix" in data and "translation" in data:
            matrix = np.asarray(data["matrix"], dtype=float)
            translation = np.asarray(data["translation"], dtype=float)
            if matrix.shape != (3, 3) or translation.shape != (3,):
                raise ValueError("matrix must be 3 x 3 and translation 3 values")
        else:
            raise ValueError(
                "expected 'affine' (4 x 4) or 'matrix' (3 x 3) and 'translation' (3)"
            )
    except (TypeError, ValueError) as err:
        raise ValueError(f"{path}: {err}") from None
    if not (np.isfinite(matrix).all() and np.isfinite(translation).all()):
        raise ValueError(f"{path}: the registration has non-finite values")
    if abs(np.linalg.det(matrix)) < 1e-6:
        raise ValueError(f"{path}: the registration matrix is singular")
    return matrix, translation


def _shear_inverse(
    shear_x: float, shear_z: float, z_in_ref: int, z_out: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``S^-1`` and ``pad`` of ``shear_volume`` in (z, y, x).

    ``S`` is ``z' = z + shear_z y``, ``x' = x + shear_x z``; ``pad`` is the z shift of
    a negative ``shear_z`` and the x shift ``x_pad`` of a negative ``shear_x``.
    """
    shear = np.array([[1.0, shear_z, 0.0], [0.0, 1.0, 0.0], [shear_x, 0.0, 1.0]])
    pad = np.array(
        [
            (z_out - z_in_ref) if shear_z < 0 else 0.0,
            0.0,
            float(x_pad(shear_x, z_in_ref)),
        ]
    )
    return np.linalg.inv(shear), pad


def sampling_transform(
    reg: ChannelRegistration, shear_x: float, shear_z: float, z_in_ref: int, z_out: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``M`` and ``b`` with ``p = M q + b`` (output voxel q -> input voxel p).

    Parameters
    ----------
    reg : ChannelRegistration
        The registration.
    shear_x, shear_z : float
        Shears of the stitch.
    z_in_ref : int
        z size of the reference's stitching crop (before the shear).
    z_out : int
        z size after the shear (a negative ``shear_z`` shifts z to start at 0).

    Returns
    -------
    M, b : numpy.ndarray
        3 x 3 and length 3.
    """
    s_inv, pad = _shear_inverse(shear_x, shear_z, z_in_ref, z_out)
    a_inv = np.linalg.inv(reg.matrix)
    origin = np.asarray(reg.origin, dtype=float)
    matrix = a_inv @ s_inv
    offset = a_inv @ (-s_inv @ pad + origin - reg.translation)
    return matrix, offset


def _crop_box_sampling(
    shear_x: float, shear_z: float, z_in_ref: int, z_out: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Sampling transform of the shear alone: output voxel -> reference crop voxel."""
    s_inv, pad = _shear_inverse(shear_x, shear_z, z_in_ref, z_out)
    return s_inv, -s_inv @ pad


def register_tile(
    corrected: da.Array,
    reg: ChannelRegistration,
    shear_x: float,
    shear_z: float,
    ref_shape: Tuple[int, int, int],
    out_shape: Tuple[int, int, int],
    out_chunks: Tuple[int, int, int],
) -> da.Array:
    """Lazily resample a corrected, split, flipped chunk into the reference frame.

    Parameters
    ----------
    corrected : dask.array.Array
        uint16 corrected chunk, shape (Z, Ys, X) (its own split frame).
    reg : ChannelRegistration
        Registration to the reference channel.
    shear_x, shear_z : float
        Shears of the stitch.
    ref_shape : tuple of int
        Shape (Z, Y, X) of the reference's stitching-cropped chunk.
    out_shape : tuple of int
        ``sheared_shape(ref_shape, shear_x, abs(shear_z))``.
    out_chunks : tuple of int
        Dask chunks of the result (y should be the whole chunk).

    Returns
    -------
    dask.array.Array
        uint16 array of shape ``out_shape``; zeros where the channel has no data.
    """
    matrix, offset = sampling_transform(
        reg, shear_x, shear_z, ref_shape[0], out_shape[0]
    )
    order = 0 if reg.is_identity else reg.order
    data = affine_transform(
        corrected,
        matrix=matrix,
        offset=offset,
        order=order,
        mode="constant",
        cval=0.0,
        output_shape=out_shape,
        output_chunks=out_chunks,
    )
    # the reference's stitching crop is a hard limit: keep only voxels inside it
    box_m, box_b = _crop_box_sampling(shear_x, shear_z, ref_shape[0], out_shape[0])
    inside = affine_transform(
        da.ones(ref_shape, dtype=np.uint8, chunks=out_chunks),
        matrix=box_m,
        offset=box_b,
        order=0,
        mode="constant",
        cval=0,
        output_shape=out_shape,
        output_chunks=out_chunks,
    )
    return da.where(inside > 0, data, 0).astype(np.uint16)


def registered_weights(
    weight: np.ndarray,
    reg: ChannelRegistration,
    shear_x: float,
    shear_z: float,
    ref_shape: Tuple[int, int, int],
    out_shape: Tuple[int, int, int],
) -> np.ndarray:
    """Resample the blend confidence ``weight`` (Z, Ys) into the reference frame.

    The (z, y) part of the transform is used, evaluated at the middle of x (exact
    unless the registration couples z or y with x). Nearest neighbour; zero where the
    channel has no data.

    Parameters
    ----------
    weight : numpy.ndarray
        Confidence per (z, y) row of the channel's split frame.
    reg, shear_x, shear_z, ref_shape, out_shape
        As in ``register_tile``.

    Returns
    -------
    numpy.ndarray
        float32, shape ``(out_shape[0], out_shape[1])``.
    """
    matrix, offset = sampling_transform(
        reg, shear_x, shear_z, ref_shape[0], out_shape[0]
    )
    x_mid = 0.5 * (out_shape[2] - 1)
    matrix2 = matrix[:2, :2]
    offset2 = matrix[:2, 2] * x_mid + offset[:2]
    box_m, box_b = _crop_box_sampling(shear_x, shear_z, ref_shape[0], out_shape[0])
    inside = scipy.ndimage.affine_transform(
        np.ones(ref_shape[:2], dtype=np.uint8),
        matrix=box_m[:2, :2],
        offset=box_m[:2, 2] * x_mid + box_b[:2],
        output_shape=out_shape[:2],
        order=0,
        mode="constant",
        cval=0,
    )
    out = scipy.ndimage.affine_transform(
        weight,
        matrix=matrix2,
        offset=offset2,
        output_shape=out_shape[:2],
        order=0,
        mode="constant",
        cval=0.0,
    )
    return np.where(inside > 0, out, 0.0).astype(np.float32)


def reference_origin(
    ref_split_y: Tuple[int, int],
    ref_stitch_y: Tuple[int, int],
    ref_stitch_z: Tuple[Optional[int], Optional[int]],
    ref_depth: int,
    ref_flip: bool,
    ref_split_z: Tuple[Optional[int], Optional[int]] = (None, None),
) -> Tuple[float, float, float]:
    """Corner (z, y, 0) of the reference stitching crop in its split, flipped frame.

    Parameters
    ----------
    ref_split_y, ref_stitch_y : tuple of int
        ``(lo, hi)`` of the reference's split and stitching y ranges, in voxels of
        the layer (as ``level_range`` gives them).
    ref_stitch_z : tuple of int or None
        ``(lo, hi)`` of the stitching z range in the raw (unflipped) z, in voxels of
        the layer; None for the whole depth.
    ref_depth : int
        z size of the reference's raw chunk at the layer.
    ref_flip : bool
        Whether the reference's camera flips z.
    ref_split_z : tuple of int or None, optional
        ``(lo, hi)`` of the split z range in the raw z, when the channels are split
        along z (default: the whole depth).

    Returns
    -------
    tuple of float
        (z, y, 0).
    """
    s_lo, s_hi = ref_split_z
    if s_lo is None or s_hi is None:
        s_lo, s_hi = 0, ref_depth
    z_lo, z_hi = ref_stitch_z
    if z_lo is None or z_hi is None:
        z_lo, z_hi = s_lo, s_hi
    oz = (s_hi - z_hi) if ref_flip else (z_lo - s_lo)
    return float(oz), float(ref_stitch_y[0] - ref_split_y[0]), 0.0


def scale_translation(translation: np.ndarray, layer: int) -> np.ndarray:
    """Convert a full-resolution translation to voxels of ``layer``."""
    return np.asarray(translation, dtype=float) / (2**layer)


def describe(reg: ChannelRegistration) -> str:
    """Describe a registration in one line for the log."""
    kind = "identity" if reg.is_identity else f"order {reg.order}"
    t = ", ".join(f"{v:.2f}" for v in reg.translation)
    return f"registration to the reference ({kind}), translation (z,y,x) = ({t}) px"
