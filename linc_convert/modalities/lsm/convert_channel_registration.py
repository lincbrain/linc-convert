"""Convert channel registrations made on brightest-z windows to the whole z crop.

``register_channels`` run with ``LINC_LSM_BRIGHT_Z`` registers the brightest z
windows of the chunks, whose first planes lie at a different sensor z for every
chunk and channel. Each chunk's affine is therefore in window frames; this moves
it to the frames of the whole split crop (what the stitch uses without the window
crop) and averages the chunks again with the same weights.

Usage::

    python -m linc_convert.modalities.lsm.convert_channel_registration <slice dir> \\
        --yaml_path meta.yaml --slice_number 131 --window 600 \\
        --registration "reg/slice131_{channel}.yaml" \\
        --out "reg/slice131_full_{channel}.yaml" --channels A594 FITC A790 A647
"""
import argparse
from typing import Any

import numpy as np
import yaml

from linc_convert.modalities.lsm.register_channels import (
    _camera_of,
    _chunks_by_number,
)
from linc_convert.modalities.lsm.stitching_utils.io import window_offset, write_yaml
from linc_convert.modalities.lsm.stitching_utils.scan_metadata import (
    get_crop,
    get_vertical_flip,
)


def to_full_frame(affine: np.ndarray, o_ref: float, o_mov: float) -> np.ndarray:
    """Move a window-frame affine to the frames of the whole z crop.

    With ``p_ref_window = A p_mov_window + t`` and ``p_window = p_full - o e_z``
    (``o`` the row of the window's first plane in the frame), the affine in the
    full frames has the translation ``t + o_ref e_z - A_lin e_z o_mov``.

    Parameters
    ----------
    affine : numpy.ndarray
        4 x 4 affine of the chunk, (z, y, x), channel -> reference.
    o_ref, o_mov : float
        Window offsets (full-resolution planes) of the reference and the channel.

    Returns
    -------
    numpy.ndarray
        The 4 x 4 affine in the full frames.
    """
    out = np.array(affine, dtype=float)
    ez = np.array([1.0, 0.0, 0.0])
    out[:3, 3] = affine[:3, 3] + o_ref * ez - affine[:3, :3] @ ez * o_mov
    return out


def convert(
    input_path: str,
    yaml_path: str,
    slice_number: int,
    window: int,
    registration: str,
    out: str,
    channels: list[str] | None = None,
) -> None:
    """Convert the registration files of all channels (see the module docstring)."""
    with open(yaml_path, encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    with open(registration.format(channel=channels[0]), encoding="utf-8") as fh:
        reference = yaml.safe_load(fh)["reference_channel"]
    ref_cam = _camera_of(params, reference)
    ref_chunks = _chunks_by_number(input_path, ref_cam)
    for channel in channels:
        with open(registration.format(channel=channel), encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh)
        if channel == reference:  # identity stays the identity
            write_yaml(out.format(channel=channel), data)
            continue
        cam = _camera_of(params, channel)
        chunks = _chunks_by_number(input_path, cam)
        crop = get_crop(params, cam, slice_number, channel, "splitCrop", True)
        ref_crop = get_crop(
            params, ref_cam, slice_number, reference, "splitCrop", True
        )
        flip = get_vertical_flip(params, cam)
        ref_flip = get_vertical_flip(params, ref_cam)
        new = []
        for entry in data["chunks"]:
            n = int(entry["chunk"])
            o_mov = window_offset(chunks[n], crop, crop[:2], flip, window)
            o_ref = window_offset(
                ref_chunks[n], ref_crop, ref_crop[:2], ref_flip, window
            )
            affine = to_full_frame(np.array(entry["affine"]), o_ref, o_mov)
            print(
                f"{channel} chunk {n}: window offsets ref {o_ref}, channel {o_mov}; "
                f"z translation {entry['affine'][0][3]:+.2f} -> {affine[0, 3]:+.2f}, "
                f"y {entry['affine'][1][3]:+.2f} -> {affine[1, 3]:+.2f}"
            )
            new.append({**entry, "affine": affine.tolist(),
                        "affine_window_frame": entry["affine"]})  # fmt: skip
        q = np.array([e["heldout_ncc_dog"] for e in new], dtype=float)
        w = np.where(np.isfinite(q) & (q > 0), q, 0.0)
        w = np.ones_like(q) if w.sum() == 0 else w
        avg = sum(wi * np.array(e["affine"]) for wi, e in zip(w, new)) / w.sum()
        text = np.array2string(avg, precision=4, suppress_small=True)
        print(f"{channel}: weighted average\n{text}")
        write_yaml(
            out.format(channel=channel),
            {**data, "affine": avg.tolist(), "chunks": new,
             "affine_window_frame": data["affine"],
             "units": data["units"].replace(
                 "channel -> reference", "whole split crop, channel -> reference"
             ),
             "converted_from_window": int(window)},
        )  # fmt: skip


def main() -> None:
    """Command line entry."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_path")
    ap.add_argument("--yaml_path", required=True)
    ap.add_argument("--slice_number", type=int, required=True)
    ap.add_argument("--window", type=int, required=True,
                    help="LINC_LSM_BRIGHT_Z of the registrations")
    ap.add_argument("--registration", required=True, help="with {channel}")
    ap.add_argument("--out", required=True, help="with {channel}")
    ap.add_argument("--channels", nargs="+", required=True)
    a = ap.parse_args()
    convert(a.input_path, a.yaml_path, a.slice_number, a.window, a.registration,
            a.out, a.channels)


if __name__ == "__main__":
    main()