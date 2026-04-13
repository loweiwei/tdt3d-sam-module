from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


def resize_mask_to_shape(mask: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    """
    Resize mask to match target shape.
    target_shape can be (H, W) or depth.shape.
    """
    if len(target_shape) < 2:
        raise ValueError("target_shape must contain at least height and width.")

    h, w = int(target_shape[0]), int(target_shape[1])
    resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return resized.astype(np.uint8)


def apply_mask_to_depth(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if depth.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Shape mismatch: depth={depth.shape}, mask={mask.shape}")

    masked_depth = depth.copy()
    masked_depth[mask == 0] = 0
    return masked_depth


def mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def backproject_masked_depth_to_points(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    mask: np.ndarray | None = None,
    depth_scale: float = 1000.0,
) -> np.ndarray:
    """
    Convert masked depth map into 3D points in camera coordinates.

    Args:
        depth: (H, W)
        intrinsic: 3x3 or 4x4 camera intrinsic matrix
        mask: optional binary mask (H, W)
        depth_scale: divide raw depth by this value

    Returns:
        points: (N, 3)
    """
    if mask is not None:
        depth = apply_mask_to_depth(depth, mask)

    if intrinsic.shape == (4, 4):
        K = intrinsic[:3, :3]
    elif intrinsic.shape == (3, 3):
        K = intrinsic
    else:
        raise ValueError("intrinsic must be 3x3 or 4x4.")

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))

    z = depth.astype(np.float32) / depth_scale
    valid = z > 0

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    points = np.stack([x[valid], y[valid], z[valid]], axis=1)
    return points.astype(np.float32)
