"""Read the chunk registration YAML written by ``register_chunks``."""

from typing import Any, Dict, List, Tuple

import numpy as np
import yaml


def _read_registration(coords_path: str) -> Tuple[Dict[str, Any], float, float]:
    """Read a ``register_chunks`` YAML: its content, mean ``y_offset`` and ``dz``."""
    with open(coords_path) as f:
        result = yaml.safe_load(f) or {}
    try:
        y_offset = float(result["weighted_average"]["y_offset"])
        dz = float(result["weighted_average"].get("dz", 0.0))
    except (KeyError, TypeError):
        raise KeyError(
            f"{coords_path} has no weighted_average.y_offset "
            "(was it written by register_chunks?)"
        )
    return result, y_offset, dz


def load_tile_positions(coords_path: str, n_tiles: int) -> Tuple[List[int], float]:
    """Turn the register_chunks result into one y start per chunk, plus its ``dz``."""
    _, y_offset, dz = _read_registration(coords_path)
    if not np.isfinite(y_offset) or y_offset <= 0:
        raise ValueError(f"weighted_average.y_offset must be > 0, got {y_offset}")
    return [int(round(i * y_offset)) for i in range(n_tiles)], dz