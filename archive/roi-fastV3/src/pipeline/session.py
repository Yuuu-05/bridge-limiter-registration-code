from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import open3d as o3d

try:
    from .. import config
except Exception:  # pragma: no cover - fallback for direct execution
    import config  # type: ignore


@dataclass
class TargetIndex:
    voxel_size: float
    eval_voxel: float
    tgt_eval_down: o3d.geometry.PointCloud
    tgt_eval_kdtree: o3d.geometry.KDTreeFlann
    tgt_down: o3d.geometry.PointCloud
    tgt_fpfh: Optional[o3d.pipelines.registration.Feature]
    camera_location: np.ndarray


def _ensure_normals(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
    camera_location: np.ndarray,
) -> None:
    if pcd.has_normals():
        return
    radius = voxel_size * 2.0
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
    )
    try:
        pcd.orient_normals_towards_camera_location(camera_location)
    except Exception:
        pcd.orient_normals_consistent_tangent_plane(50)


def build_target_index(
    target_pcd_cropped: o3d.geometry.PointCloud,
    voxel_size: float,
    camera_location: Optional[np.ndarray] = None,
) -> TargetIndex:
    """
    Build reusable target-level pre-processing artefacts (down-sampling, KDTree, normals).
    """
    camera_location = (
        camera_location if camera_location is not None else np.array([0.0, 0.0, -2.0])
    )

    eval_voxel = max(float(voxel_size) * 2.5, 0.01)
    tgt_eval_down = target_pcd_cropped.voxel_down_sample(eval_voxel)
    if len(tgt_eval_down.points) == 0:
        tgt_eval_down = target_pcd_cropped
    tgt_eval_kdtree = o3d.geometry.KDTreeFlann(tgt_eval_down)

    tgt_down = target_pcd_cropped.voxel_down_sample(float(voxel_size))
    if len(tgt_down.points) == 0:
        tgt_down = target_pcd_cropped

    tgt_down = tgt_down
    _ensure_normals(tgt_down, float(voxel_size), camera_location)

    def _should_compute_fpfh() -> bool:
        return bool(
            getattr(config, "USE_RANSAC_REGISTRATION", False)
            or getattr(config, "USE_TEASER_REGISTRATION", False)
        )

    tgt_fpfh: Optional[o3d.pipelines.registration.Feature] = None
    if _should_compute_fpfh():
        radius_feature = float(voxel_size) * 5.0
        tgt_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            tgt_down,
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100),
        )

    return TargetIndex(
        voxel_size=float(voxel_size),
        eval_voxel=float(eval_voxel),
        tgt_eval_down=tgt_eval_down,
        tgt_eval_kdtree=tgt_eval_kdtree,
        tgt_down=tgt_down,
        tgt_fpfh=tgt_fpfh,
        camera_location=camera_location,
    )
