"""Create 2D/3D mosaic from tile information in YAML file."""

import logging
import os.path as op
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

import cyclopts
import dask.array as da
import nibabel as nib
import numpy as np
import yaml
from cyclopts import Parameter
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from linc_convert.modalities.psoct.cli import psoct
from linc_convert.utils.io.matlab_array_wrapper import as_arraywrapper
from linc_convert.utils.io.zarr import from_config, open_array, open_group
from linc_convert.utils.io.zarr.helpers import (
    _compute_zarr_layout as compute_zarr_layout,
)
from linc_convert.utils.nifti_header import build_nifti_header
from linc_convert.utils.stitch import MosaicInfo, TileInfo
from linc_convert.utils.zarr_config import (
    GeneralConfig,
    NiftiConfig,
    ZarrConfig,
    autoconfig,
)

logger = logging.getLogger(__name__)

mosaic = cyclopts.App(name="mosaic", help_format="markdown")
psoct.command(mosaic)


def _load_tile_info_yaml(yaml_file: str) -> dict:
    """Load tile information from YAML file."""
    with open(yaml_file, "r") as f:
        return yaml.safe_load(f)


def _load_image_tile(file_path: str, key: str = None) -> da.Array:
    """
    Load 2D image from a file with lazy loading support.

    Supports:
    - .mat files (MATLAB)
    - Zarr archives (groups or arrays)
    - NIfTI files (with mmap for lazy loading)
    - Other formats via dask-image
    """
    # Check for .mat files
    if file_path.endswith(".mat"):
        wrapper = as_arraywrapper(file_path, key)
        if not hasattr(wrapper, "dtype"):
            raise ValueError(f"Could not load array from {file_path}")
        data = wrapper
        return da.from_array(data, chunks="auto")

    if file_path.endswith(".zarr"):
        # Try to open as zarr group first
        try:
            zarr_group = open_group(file_path, mode="r")
            # It's a group, try to get array '0'
            if "0" in zarr_group.keys():
                zarr_array_wrapper = zarr_group["0"]
                data = da.from_array(
                    zarr_array_wrapper, chunks=zarr_array_wrapper.chunks
                )
            else:
                raise ValueError(
                    f"Zarr group at {file_path} does not contain array '0'"
                )
        except (ValueError, KeyError):
            # Try as array
            zarr_array_wrapper = open_array(file_path, mode="r")
            data = da.from_array(zarr_array_wrapper, chunks=zarr_array_wrapper.chunks)
        return data

    # Check for NIfTI files
    if file_path.endswith((".nii", ".nii.gz")):
        img = nib.load(file_path)
        img_data = img.get_fdata()
        data = da.from_array(img_data, chunks=img_data.shape)
        return data

    # Try dask-image as fallback
    try:
        import dask_image.imread  # noqa: F401

        data = dask_image.imread.imread(file_path)
    except ImportError:
        raise ValueError(
            f"Could not load {file_path}. "
            "Supported formats: .mat, .zarr, .nii/.nii.gz, or formats supported by "
            "dask-image"
        )
    except Exception as e:
        raise ValueError(f"Failed to load {file_path} with dask-image: {e}")

    # For jpeg, a single image is one frame, so drop that leading axis.
    if data.shape[0] == 1:
        data = data[0]
    if data.ndim >= 2:
        data = da.swapaxes(data, 0, 1)
    return data

def _save_jpeg(image: np.ndarray, output_path: str, quality: int = 95) -> None:
    """Save image as JPEG."""
    # Save as RGB
    if image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8:
        Image.fromarray(image, "RGB").save(output_path, "JPEG", quality=quality)
        return
    # Reduce to two dimensions
    if image.ndim==3:
        image = np.squeeze(image)
    # Normalize to 0-255 range
    img_min = np.nanmin(image)
    img_max = np.nanmax(image)
    if img_max > img_min:
        normalized = ((image - img_min) / (img_max - img_min) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(image, dtype=np.uint8)

    # Convert to PIL Image and save
    pil_image = Image.fromarray(normalized)
    pil_image.save(output_path, "JPEG", quality=quality)

def _angle_to_rgb(angles: np.ndarray, background: Optional[np.ndarray] = None
                  ) -> np.ndarray:
    """Convert angles in array to RGB values.""" 
    # Get rid of singleton dimension
    angles = np.squeeze(angles).astype(np.float32)
    # NaN becomes black
    if background is not None:
        angles = np.where(np.squeeze(background), np.nan, angles)  
    import matplotlib.cm as cm
    period = 180
    hue = (angles % period) / period
    rgba = cm.hsv(hue) 
    rgb = (rgba[..., :3] * 255.0).round().astype(np.uint8)
    return rgb

def _orientation_wheel(size: int, inner: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Return an RGB orientation ring (size, size, 3) and its pixel mask."""
    c = (size - 1) / 2
    dy, dx = np.mgrid[0:size, 0:size] - c
    r = np.hypot(dx, dy) / c
    # 0° = +x (right), positive angles toward -y (up), so +90 lands at the top
    phi = np.degrees(np.arctan2(-dy, dx))
    outside = (r > 1) | (r < inner)
    return _angle_to_rgb(phi, background=outside), ~outside

def _add_orientation_wheel(
    rgb: np.ndarray, frac: float = 0.1, pad: int = 10
) -> np.ndarray:
    """Draw a labelled orientation wheel in the top-right corner of an RGB image."""
    h, w = rgb.shape[:2]
    size = max(96, int(min(h, w) * frac))  # wheel diameter
    margin = size // 4  # room for labels around the ring
    box = size + 2 * margin
    if box + pad > min(h, w):
        logger.warning("Image too small for orientation wheel; skipping")
        return rgb
    wheel, inside = _orientation_wheel(size)
    y0, x0 = pad, w - pad - box
    rgb = rgb.copy()
    rgb[y0 : y0 + box, x0 : x0 + box] = 0  # dark panel
    region = rgb[y0 + margin : y0 + margin + size, x0 + margin : x0 + margin + size]
    region[inside] = wheel[inside]

    img = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=max(10, margin // 2))
    cx, cy, rad = x0 + box / 2, y0 + box / 2, size / 2 + margin / 2
    for a in (-90, -45, 0, 45, 90):
        t = np.radians(a)
        pos = (cx + rad * np.cos(t), cy - rad * np.sin(t))
        label = f"{a:+d}°" if a != 0 else "0°"
        draw.text(pos, label, font=font, anchor="mm", fill="white")
    return np.asarray(img)

def _save_tile_grid(
    tiles: List[TileInfo],
    labels: List[str],
    full_shape: tuple,
    output_path: str,
) -> None:
    """Save numbered tile footprints in mosaic orientation as a JPEG diagram.

    Coordinates must already be normalized by ``MosaicInfo.stitch``. The
    diagram uses x horizontally and y vertically, matching the JPEG preview.
    Only tile geometry is read; image pixels are not computed.
    """
    width, height = full_shape[:2]
    scale = 2400 / max(width, height)
    margin = 24
    grid = Image.new(
        "RGB",
        (round(width * scale) + 2 * margin, round(height * scale) + 2 * margin),
        "white",
    )
    draw = ImageDraw.Draw(grid)
    font_size = max(
        8, min(24, int(min(min(t.image.shape[:2]) for t in tiles) * scale / 5))
    )
    font = ImageFont.load_default(size=font_size)
    centers = []
    for tile in tiles:
        tile_width, tile_height = tile.image.shape[:2]
        x0 = margin + tile.x * scale
        y0 = margin + tile.y * scale
        x1 = margin + (tile.x + tile_width) * scale
        y1 = margin + (tile.y + tile_height) * scale
        draw.rectangle((x0, y0, x1, y1), outline="#225588", width=2)
        centers.append(((x0 + x1) / 2, (y0 + y1) / 2))
    # Draw labels last so neighboring outlines cannot obscure the numbers.
    for center, label in zip(centers, labels):
        box = draw.textbbox(center, label, font=font, anchor="mm")
        draw.rectangle(
            (box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill="white"
        )
        draw.text(center, label, font=font, anchor="mm", fill="black")
    grid.save(output_path, "JPEG", quality=95)


def _save_tiff(image: np.ndarray, output_path: str) -> None:
    """Save image as TIFF without normalization - data is saved as-is."""
    try:
        import tifffile

        # Save data as-is without any normalization or scaling
        # Preserve original dtype and values
        #tifffile.imwrite(output_path, image)
        photometric = "rgb" if image.ndim == 3 and image.shape[-1] == 3 else None
        tifffile.imwrite(output_path, image, photometric=photometric)
    except ImportError:
        raise ValueError("tifffile is not installed")


def _load_mask(mask_path: str) -> Union[da.Array, np.ndarray]:
    """
    Load a binary mask from a file.

    Supports the same formats as _load_image_tile but expects a 2D binary mask.

    Parameters
    ----------
    mask_path : str
        Path to mask file.
    keep_lazy : bool
        If True, keep mask as lazy dask array. If False, compute and return numpy array.

    Returns
    -------
    Union[da.Array, np.ndarray]
        Binary mask (0 or 1) as dask array or numpy array.
    """
    # Use the same loading function as tiles
    mask = _load_image_tile(mask_path, key=None)

    # Ensure it's a 2D array
    if mask.ndim != 2:
        if mask.ndim == 3 and mask.shape[2] == 1:
            mask = mask[:, :, 0]
        else:
            raise ValueError(f"Mask must be 2D, got shape {mask.shape}")

    return (mask > 0).astype(bool)


def _apply_mask(result: da.Array, mask: da.Array) -> da.Array:
    """
    Apply mask to result using optimized Dask operations.

    This function structures the computation so that Dask can optimize by
    checking mask values first. The key optimization is:
    1. Align mask and result chunks so blocks correspond
    2. Use map_blocks with a function that can see both mask and result
    3. Structure the computation graph so mask information is available

    While Dask's lazy evaluation means result blocks are still in the graph,
    the aligned chunks and structured computation allow the scheduler to
    optimize execution. In practice, the scheduler can prioritize computing
    mask blocks first and use that information to optimize result computation.

    Parameters
    ----------
    result : da.Array
        The result array to mask.
    mask : da.Array
        Binary mask (0 or 1) with matching shape.

    Returns
    -------
    da.Array
        Masked result array.
    """
    # Handle different dimensionalities - broadcast mask if needed
    if result.ndim > mask.ndim:
        # Result has extra dimensions (e.g., 3D result with 2D mask)
        # Broadcast mask to match result shape
        for _ in range(result.ndim - mask.ndim):
            mask = mask[..., np.newaxis]

    # Ensure mask chunks align with result chunks for efficient computation
    # This is critical: aligned chunks allow Dask to see block-level relationships
    # and the scheduler can use mask block information to optimize result computation
    if mask.chunks != result.chunks:
        mask = mask.rechunk(result.chunks[:2] + mask.chunks[2:])

    # Use map_blocks with aligned chunks
    # The function receives both result and mask blocks, allowing it to
    # apply the mask efficiently. With aligned chunks, Dask's scheduler
    # can see the relationship and optimize block-level computation.
    def _mask_block(
        result_block: da.Array,
        mask_block: da.Array,
        *args: List[Any],
        block_info: Optional[dict] = None,
        **kwargs: Dict[str, Any],
    ) -> da.Array:
        """
        Apply mask to a block.

        With aligned chunks, this function receives corresponding blocks
        of result and mask. The multiplication naturally zeros out where
        mask is 0, and Dask can optimize the computation graph accordingly.
        """
        if mask_block.sum() == 0:
            return np.zeros_like(result_block)
        return result_block * mask_block

    # Apply mask using map_blocks with aligned chunks
    # This structure allows Dask to optimize block-level computation
    # The scheduler can use mask information to optimize result computation
    return da.map_blocks(
        _mask_block,
        result,
        mask,
        dtype=result.dtype,
        chunks=result.chunks,
    )


@mosaic.default
@autoconfig
def mosaic2d(
    tile_info_file: str,
    *,
    jpeg_output: Annotated[Optional[str], Parameter(name=["--jpeg", "-j"])] = None,
    print_grid: Optional[str] = None,
    tiff_output: Annotated[Optional[str], Parameter(name=["--tiff", "-t"])] = None,
    nifti_output: Optional[str] = None,
    tile_overlap: (
        float | tuple[float, float] | list[float, float] | Literal["auto"]
    ) = 0.2,
    circular_mean: bool = False,
    angle_to_rgb: bool = False,
    angle_units: Literal["deg", "rad"] = "deg",
    color_wheel: bool = True,
    clip_x: int = 0,
    clip_y: int = 0,
    mask: Optional[str] = None,
    focus_plane: Optional[str] = None,
    normalize_focus_plane: bool = False,
    crop_focus_plane_depth: int = 500,
    crop_focus_plane_offset: int = 30,
    voxel_size_xyz: Annotated[
        Optional[list[float]], Parameter(name=["--voxel-size", "-s"])
    ] = None,
    zarr_config: ZarrConfig = None,
    general_config: GeneralConfig = None,
    nifti_config: NiftiConfig = None,
) -> None:
    """
    Create 2D mosaic from tile information in YAML file.

    Parameters
    ----------
    tile_info_file : str
        Path to YAML file containing tile information.
    jpeg_output : str, optional
        Path to save JPEG preview image.
    print_grid : str, optional
        Path to save a JPEG diagram of tile boundaries and numbers in mosaic
        orientation, including overlaps and gaps. Labels use YAML tile_number,
        falling back to the one-based YAML entry index. Skipped tiles are omitted.
        The diagram shows tile footprints before masking, scaled to fit 2400 pixels
        on its longest axis, plus margins.
    tiff_output : str, optional
        Path to save TIFF image.
    tile_overlap : float | Tuple[float, float] | List[float, float] | Literal["auto"]
        Tile overlap in pixels. If "auto", compute from tile coordinates.
    circular_mean : bool
        Whether to use circular mean for blending.
    angle_to_rgb : bool
        Whether to color pixels based on in-plane angles. Use for orientation tiles.
        Saves to JPEG and TIFF outputs and leaves NIfTI and Zarr outputs with raw
        angles.
    angle_units: Literal["deg", "rad"]
        The units of the angles contained in the files. Only applies when angle_to_rgb
        is true. Defaults is "deg".
    color_wheel : bool
        With angle_to_rgb, draw an orientation colour wheel in the top-right
        corner of the jpeg and tiff images. The wheel's colors and degree
        labels are always self-consistent with the angle-to-RGB mapping used
        on the data, so no manual tuning is needed.
    clip_x : int
        Number of pixels to clip from the left side of each tile. Coordinates will be
        shifted accordingly.
    clip_y : int
        Number of pixels to clip from the top side of each tile. Coordinates will be
        shifted accordingly.
    mask : str, optional
        Path to binary mask file to apply to the result. Mask should be 2D and match
        the result dimensions.
    focus_plane : str, optional
        Path to focus plane NIfTI file for depth shifting.
    normalize_focus_plane : bool
        Whether to normalize the focus plane by the minimum value.
    crop_focus_plane_depth : int
        Number of pixels to crop below the focus plane.
    crop_focus_plane_offset : int
        Offset of the focus plane to crop below the minimum value.
    voxel_size_xyz : list[float], optional
        Voxel size in x, y, z directions, in millimeters.
    zarr_config : ZarrConfig, optional
        Zarr configuration.
    general_config : GeneralConfig, optional
        General configuration.
    nifti_config : NiftiConfig, optional
        NIfTI configuration.
    """
    logger.info("Started mosaic2d")

    # Load tile information from YAML
    tile_info = _load_tile_info_yaml(tile_info_file)

    # Extract configuration from YAML
    tiles_config = tile_info.get("tiles", [])
    if not tiles_config:
        raise ValueError("No tiles found in YAML file")

    # Get metadata
    metadata = tile_info.get("metadata", {})
    if voxel_size_xyz is None:
        voxel_size_xyz = metadata.get("scan_resolution", [10, 10, 2.5])
    if len(voxel_size_xyz)==2:
        voxel_size_xyz.append(1)
    file_key = metadata.get("file_key")  # Key for mat file array
    base_dir = metadata.get("base_dir", ".")
    # Get clip values from metadata if not provided as parameters
    if clip_x == 0:
        clip_x = metadata.get("clip_x", 0)
    if clip_y == 0:
        clip_y = metadata.get("clip_y", 0)

    # Get mask from metadata if not provided as parameter
    if mask is None:
        mask = metadata.get("mask")

    # Use tile_overlap from function parameter (defaults to "auto")
    # If "auto" and metadata has tile_overlap, use that instead
    if tile_overlap == "auto" and "tile_overlap" in metadata:
        tile_overlap = metadata.get("tile_overlap", "auto")

    # Process each tile and collect TileInfo objects
    tile_infos = []
    tile_labels = []

    logger.info(f"Loading and processing {len(tiles_config)} tiles")
    for tile_index, tile in enumerate(tqdm(tiles_config, desc="Processing tiles"), 1):
        x = tile.get("x")
        y = tile.get("y")
        file_path = tile.get("filepath")
        if x is None or y is None or file_path is None:
            logger.warning(f"Skipping incomplete tile: {tile}")
            continue
        if base_dir:
            file_path = op.join(base_dir, file_path)
        if not op.exists(file_path):
            logger.warning(f"Tile file not found: {file_path}, skipping")
            continue

        # Load 2D image
        try:
            image = _load_image_tile(file_path, file_key)
            if image.ndim == 3 and image.shape[2] == 1:
                image = image[..., 0]
            if angle_units == "rad" and angle_to_rgb:
              image = da.rad2deg(image)

        except Exception as e:
            logger.warning(f"Failed to load {file_path}: {e}, skipping")
            continue
        # Apply clipping if specified
        if clip_x > 0 or clip_y > 0:
            # Clip from left (clip_x) and top (clip_y)
            # This removes pixels from the left and top edges
            if image.ndim == 2:
                image = image[clip_x:, clip_y:]
            elif image.ndim >= 3:
                image = image[clip_x:, clip_y:, ...]
            else:
                logger.warning(
                    f"Unexpected image dimensions {image.ndim} for {file_path}"
                )
                continue

            # Shift coordinates to account for clipping
            # After clipping clip_x pixels from the left, the remaining content
            # represents what was at position clip_x in the original tile.
            # To align this correctly in the mosaic, we shift coordinates by +clip_x
            # and +clip_y
            x = int(x) + clip_x
            y = int(y) + clip_y
        else:
            x = int(x)
            y = int(y)

        # Create TileInfo
        tile_infos.append(TileInfo(x=x, y=y, image=image))
        tile_labels.append(str(tile.get("tile_number", tile_index)))

    if not tile_infos:
        raise ValueError("No valid tiles were processed")

    if focus_plane:
        focus_plane = nib.load(focus_plane).get_fdata().astype(np.uint16)
        focus_plane = focus_plane.squeeze()
        if normalize_focus_plane:
            focus_plane = focus_plane - focus_plane.min()
        focus_plane = focus_plane + crop_focus_plane_offset
        if clip_x or clip_y:
            focus_plane = focus_plane[clip_x:, clip_y:]
        z = np.arange(crop_focus_plane_depth, dtype=np.int32)[None, None, :]
        idx = z + focus_plane[..., None]
        idx = idx[..., None]

        def apply_focus_plane(image: da.Array) -> da.Array:
            nonlocal idx
            result = np.take_along_axis(image, idx, axis=2)
            return result

        all_images = da.stack([tile.image for tile in tile_infos], axis=-1)
        (
            all_images.shape[0],
            all_images.shape[1],
            crop_focus_plane_depth,
            all_images.shape[3],
        )
        all_images = all_images.map_blocks(
            apply_focus_plane,
            dtype=all_images.dtype,
            chunks=(
                all_images.chunks[0],
                all_images.chunks[1],
                crop_focus_plane_depth,
                1,
            ),
        )
        for i, tile in enumerate(tile_infos):
            tile.image = all_images[..., i]
    # Create MosaicInfo for 2D mosaic - dimensions and coordinates extracted from tiles
    # Stitch tiles using MosaicInfo
    logger.info("Stitching tiles")

    mosaic = MosaicInfo.from_tiles(
        tiles=tile_infos,
        depth=crop_focus_plane_depth if focus_plane is not None else None,  # 2D mosaic
        chunk_size=None,  # Will use tile dimensions
        circular_mean=circular_mean,
        tile_overlap=tile_overlap,
    )

    # Stitch using lazy dask operations
    result = mosaic.stitch()

    if print_grid:
        logger.info(f"Saving numbered tile grid: {print_grid}")
        _save_tile_grid(tile_infos, tile_labels, mosaic.full_shape, print_grid)

    # Apply mask if provided
    mask_array = None
    if mask:
        logger.info(f"Loading and applying mask: {mask}")
        try:
            # Load mask as lazy dask array for optimization
            mask_array = _load_mask(mask)

            # Check if mask dimensions match result (accounting for broadcasting)
            mask_2d_shape = (
                mask_array.shape[:2] if mask_array.ndim >= 2 else mask_array.shape
            )
            result_2d_shape = result.shape[:2] if result.ndim >= 2 else result.shape
            if mask_2d_shape != result_2d_shape:
                logger.error(
                    f"Mask shape {mask_array.shape} does not match result shape "
                    f"{result.shape}. "
                )
            result = _apply_mask(result, mask_array)
            logger.info("Mask applied successfully (optimized for Dask)")

        except Exception as e:
            logger.error(f"Failed to load or apply mask: {e}")
            raise

    if nifti_output or jpeg_output or tiff_output:
        result = np.array(result)

    # Save NIfTI file if requested
    if nifti_output:
        logger.info(f"Saving NIfTI file: {nifti_output}")
        # Create affine matrix for 2D image
        affine = np.eye(4)
        nii_img = nib.Nifti1Image(result, affine)
        nii_img.header.set_xyzt_units(xyz="mm", t="sec")
        #nii_img.header.set_zooms(voxel_size_xyz)
        nii_img.header.set_zooms(voxel_size_xyz[: result.ndim])
        nib.save(nii_img, nifti_output)
        logger.info("NIfTI file saved successfully")
    result = result.T

    # Format for saving to jpeg or tiff
    preview = result
    if angle_to_rgb and (jpeg_output or tiff_output):
        background = ~np.isfinite(result)
        if mask_array is not None:
            background |= np.asarray(mask_array).T == 0
        preview = _angle_to_rgb(result, background=background)

    # Save TIFF if requested (no color wheel overlay)
    if tiff_output:
        logger.info(f"Saving TIFF: {tiff_output}")
        _save_tiff(preview, tiff_output)

    # Save JPEG if requested
    if jpeg_output:
        logger.info(f"Saving JPEG preview: {jpeg_output}")
        jpeg_preview = preview
        if angle_to_rgb and color_wheel:
            jpeg_preview = _add_orientation_wheel(jpeg_preview)
        _save_jpeg(jpeg_preview, jpeg_output)


    # Save to Zarr if output is specified
    if general_config.out:
        logger.info(f"Saving to Zarr: {general_config.out}")

        # Add singleton z axis to match the ["z", "y", "x"] OME-Zarr axes
        result = result[np.newaxis]

        # Compute zarr layout for 2D
        chunk, shard = compute_zarr_layout(result.shape, np.float32, zarr_config)

        # Prepare Zarr group (similar to single_volume.py)
        zgroup = from_config(general_config.out, zarr_config)

        # Create array and write data directly (like single_volume.py)
        dataset = zgroup.create_array(
            "0",
            shape=result.shape,
            dtype=np.float32,
            chunk=chunk,
            shard=shard,
            zarr_config=zarr_config,
        )
        # Write data directly using indexing (similar to single_volume.py)
        if isinstance(result, da.Array):
            if shard:
                result = da.rechunk(result, chunks=shard)
            else:
                result = da.rechunk(result, chunks=chunk)

            da.store(result, dataset, compute=True)

        else:
            dataset[...] = result

        # Generate pyramid and metadata
        logger.info("Generating pyramid and metadata")
        zgroup.generate_pyramid()
        logger.info("Finished generating pyramid")
        logger.info("Writing OME-Zarr metadata")
        zgroup.write_ome_metadata(
            ["z", "y", "x"], space_scale=voxel_size_xyz[::-1], space_unit="millimeter"
        )

        if nifti_config and nifti_config.nii:
            header = build_nifti_header(
                zgroup=zgroup,
                voxel_size_zyx=voxel_size_xyz[::-1],
                unit="millimeter",
                nii_config=nifti_config,
            )
            zgroup.write_nifti_header(header)

    else:
        logger.info("Skipping Zarr output (no output path specified)")

    logger.info("Finished mosaic2d")
