# src/core/registration.py
# -*- coding: utf-8 -*-
"""
RANSAC + ICP 配准（Open3D）
"""
from __future__ import annotations
import time
import copy
from typing import Optional, Tuple
import numpy as np
import open3d as o3d

# 相对/绝对导入兼容
try:
    from .. import config
    from ..utils.visualization_utils import display_pcds
    from .robust_registration_optimized import robust_ransac_registration_fast
except Exception:
    import config  # type: ignore

    try:
        from utils.visualization_utils import display_pcds  # type: ignore
        from core.robust_registration_optimized import robust_ransac_registration_fast  # type: ignore
    except Exception:
        # 无可视化依赖时的兜底
        def display_pcds(*args, **kwargs):
            pass

        def robust_ransac_registration_fast(*args, **kwargs):
            return np.eye(4), 0.0


def preprocess_for_registration(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
    compute_fpfh: bool = False,
) -> Tuple[o3d.geometry.PointCloud, Optional[o3d.pipelines.registration.Feature]]:
    """预处理点云，可选择性计算FPFH特征"""
    print(f"    > 下采样 (voxel={voxel_size:.4f})")
    pcd_down = pcd.voxel_down_sample(voxel_size)

    radius_normal = voxel_size * 2.0
    print(f"    > 估计法线 (r={radius_normal:.4f})")
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    pcd_fpfh: Optional[o3d.pipelines.registration.Feature] = None
    if compute_fpfh:
        radius_feature = voxel_size * 5.0
        print(f"    > 计算FPFH特征 (r={radius_feature:.4f})")
        pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd_down,
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
        )
    else:
        print("    > 跳过FPFH计算 (已禁用)")

    return pcd_down, pcd_fpfh


def _try_orient_normals(pcd: o3d.geometry.PointCloud, k: int = 50) -> None:
    """一致化法线方向；忽略失败"""
    try:
        pcd.orient_normals_consistent_tangent_plane(k)
    except Exception:
        pass


def registration(
    source_pcd: o3d.geometry.PointCloud,
    target_pcd: o3d.geometry.PointCloud,
    voxel_size: float,
) -> Tuple[np.ndarray, float]:
    """
    点云配准主函数
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        voxel_size: 体素大小
    
    Returns:
        Tuple[np.ndarray, float]: (变换矩阵, 总耗时)
    """
    # 检查是否使用优化版本
    if getattr(config, "USE_FAST_REGISTRATION", False):
        print("\n--- 使用优化版本的快速配准 ---")
        # 使用默认相机位置
        camera_location = np.array([0.0, 0.0, -2.0])
        transform, total_time = robust_ransac_registration_fast(
            source_pcd, target_pcd, camera_location, voxel_size
        )
        return transform, total_time

    # 原始版本的配准流程
    total_start = time.time()

    if getattr(config, "USE_RANSAC_REGISTRATION", True):
        print("\n--- 配准模式: RANSAC + ICP ---")

        # 预处理（下采样+法线/FPFH）
        print("\n--- 步骤 3.1: 预处理点云 ---")
        src_down, src_fpfh = preprocess_for_registration(source_pcd, voxel_size, compute_fpfh=True)
        tgt_down, tgt_fpfh = preprocess_for_registration(target_pcd, voxel_size, compute_fpfh=True)

        # RANSAC 全局粗配准
        print("\n--- 步骤 3.2: RANSAC 全局粗配准 ---")
        dist_th_ransac = voxel_size * 2.0
        ransac_criteria = o3d.pipelines.registration.RANSACConvergenceCriteria(50_000, 0.999)
        ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_down, tgt_down, src_fpfh, tgt_fpfh, True, dist_th_ransac,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3, [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.85),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_th_ransac),
            ],
            ransac_criteria
        )
        print("    > RANSAC 完成")

        if getattr(config, "VISUALIZATION_ENABLED", False):
            print("    > 可视化 RANSAC 作用在完整点云上的结果")
            src_ransac = copy.deepcopy(source_pcd).transform(ransac_result.transformation)
            display_pcds([src_ransac, target_pcd], window_title="RANSAC 粗配准（ICP 前）")

        initial_T = ransac_result.transformation
    else:
        print("\n--- 配准模式: 仅ICP ---")
        print("    > 跳过 RANSAC，使用单位初始变换")
        initial_T = np.eye(4, dtype=np.float64)

    # ICP 精配准
    print("\n--- 步骤 3.3: Point-to-Plane ICP 精配准 ---")
    if not source_pcd.has_normals():
        source_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    if not target_pcd.has_normals():
        target_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    _try_orient_normals(target_pcd, 50)

    dist_th_icp = voxel_size * 0.5
    icp_result = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd, dist_th_icp, initial_T,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
    )
    print(f"    > ICP 完成: fitness={icp_result.fitness:.4f}, rmse={icp_result.inlier_rmse:.4f}")

    total_time = time.time() - total_start
    return icp_result.transformation, total_time
