# src/core/teaser_registration.py
# -*- coding: utf-8 -*-
"""
TEASER++ 全局 + ICP 配准
"""
from __future__ import annotations
import time
import copy
from typing import Tuple, Optional
import numpy as np
import open3d as o3d

# 相对/绝对导入兼容
try:
    from .. import config
except Exception:
    import config  # type: ignore

try:
    import teaserpp_python as teaserpp
    TEASER_AVAILABLE = True
except Exception:
    TEASER_AVAILABLE = False
    print("警告: 未检测到 teaserpp_python，将无法使用 TEASER++。请: pip install teaserpp-python")

# ------------------ 预处理 ------------------ #
def preprocess_for_teaser(pcd: o3d.geometry.PointCloud, voxel_size: float) -> Tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    print(f"    > 体素下采样 (voxel={voxel_size:.4f})")
    pcd_down = pcd.voxel_down_sample(voxel_size)

    r_n = voxel_size * 2.0
    print(f"    > 法线估计 (r={r_n:.4f})")
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=r_n, max_nn=30))

    r_f = voxel_size * 5.0
    print(f"    > FPFH特征 (r={r_f:.4f})")
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down, o3d.geometry.KDTreeSearchParamHybrid(radius=r_f, max_nn=100)
    )
    return pcd_down, pcd_fpfh

# ------------------ 对应构建（KDTree + ratio + mutual） ------------------ #
def find_correspondences_fpfh(source_fpfh: o3d.pipelines.registration.Feature,
                              target_fpfh: o3d.pipelines.registration.Feature,
                              ratio: float = 0.85,
                              mutual_filter: bool = True) -> np.ndarray:
    sf = source_fpfh.data.T.astype(np.float32)  # (Ns, 33)
    tf = target_fpfh.data.T.astype(np.float32)  # (Nt, 33)

    # KDTree on target features
    kdt_t = o3d.geometry.KDTreeFlann(tf.T)
    s2t = np.full((sf.shape[0],), -1, dtype=np.int32)

    for i, f in enumerate(sf):
        # 用 k=2 做 ratio test
        _, idx, dist = kdt_t.search_knn_vector_xd(f.astype(np.float64), 2)
        if len(idx) < 2:
            continue
        d0, d1 = float(dist[0]), float(dist[1])
        # 防止除0
        if d0 <= 1e-12:
            s2t[i] = idx[0]
            continue
        if (np.sqrt(d0) / (np.sqrt(d1) + 1e-12)) < ratio:
            s2t[i] = idx[0]

    valid_s = np.where(s2t >= 0)[0]
    s2t_valid = s2t[valid_s]

    if mutual_filter:
        kdt_s = o3d.geometry.KDTreeFlann(sf.T)
        t2s = np.full((tf.shape[0],), -1, dtype=np.int32)
        for j, f in enumerate(tf):
            _, idx, _ = kdt_s.search_knn_vector_xd(f.astype(np.float64), 1)
            if idx:
                t2s[j] = idx[0]
        mutual_mask = (t2s[s2t_valid] == valid_s)
        src_idx = valid_s[mutual_mask]
        tgt_idx = s2t_valid[mutual_mask]
    else:
        src_idx, tgt_idx = valid_s, s2t_valid

    return np.column_stack([src_idx, tgt_idx])

# ------------------ TEASER++ 全局配准 ------------------ #
def teaser_registration(source_pcd: o3d.geometry.PointCloud,
                        target_pcd: o3d.geometry.PointCloud,
                        voxel_size: float,
                        noise_bound: Optional[float] = None) -> Tuple[np.ndarray, dict]:
    if not TEASER_AVAILABLE:
        raise ImportError("TEASER++ 未安装：pip install teaserpp-python")

    print("\n--- 使用 TEASER++ 进行鲁棒全局配准 ---")
    t0 = time.time()

    # 预处理
    src_down, src_fpfh = preprocess_for_teaser(source_pcd, voxel_size)
    tgt_down, tgt_fpfh = preprocess_for_teaser(target_pcd, voxel_size)
    print(f"    > 下采样后: src={len(src_down.points)} pts, tgt={len(tgt_down.points)} pts")

    # 对应构建
    print("    > 基于 FPFH 寻找对应点 (KDTree + ratio + mutual)...")
    corres = find_correspondences_fpfh(src_fpfh, tgt_fpfh, ratio=0.85, mutual_filter=True)
    print(f"    > 对应点数: {len(corres)}")
    if len(corres) < 3:
        print("    ❌ 对应点不足，返回单位矩阵")
        return np.eye(4), {'success': False, 'num_correspondences': len(corres)}

    src_corr = np.asarray(src_down.points, dtype=np.float64)[corres[:, 0]]
    tgt_corr = np.asarray(tgt_down.points, dtype=np.float64)[corres[:, 1]]

    # 参数
    nb = noise_bound if noise_bound is not None else max(voxel_size * 0.5, 0.03)
    params = teaserpp.RobustRegistrationSolver.Params()
    params.noise_bound = float(nb)
    params.cbar2 = 1.0
    params.estimate_scaling = False
    params.rotation_max_iterations = 100
    params.rotation_gnc_factor = 1.4
    params.rotation_estimation_algorithm = teaserpp.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    params.rotation_cost_threshold = 0.005
    print(f"    > TEASER 参数: noise_bound={params.noise_bound:.4f}")

    # 求解
    try:
        solver = teaserpp.RobustRegistrationSolver(params)
        solver.solve(np.ascontiguousarray(src_corr.T), np.ascontiguousarray(tgt_corr.T))
        sol = solver.getSolution()
    except Exception as e:
        print(f"    ❌ TEASER 求解异常: {e}")
        return np.eye(4), {'success': False, 'num_correspondences': len(corres)}

    T = np.eye(4)
    T[:3, :3] = sol.rotation
    T[:3, 3] = sol.translation

    # 质量评估
    src_tf = copy.deepcopy(src_down).transform(T)
    eval_res = o3d.pipelines.registration.evaluate_registration(
        src_tf, tgt_down, voxel_size * 1.5
    )

    info = {
        'success': True,
        'num_correspondences': int(len(corres)),
        'num_inliers': int(getattr(sol, "num_inliers", -1)),
        'fitness': float(eval_res.fitness),
        'inlier_rmse': float(eval_res.inlier_rmse),
        'time': float(time.time() - t0),
        'noise_bound': float(params.noise_bound),
    }
    print(f"    > TEASER 完成: time={info['time']:.3f}s, fit={info['fitness']:.4f}, rmse={info['inlier_rmse']:.4f}")
    return T, info

# ------------------ TEASER++ + ICP ------------------ #
def teaser_plus_icp_registration(source_pcd: o3d.geometry.PointCloud,
                                 target_pcd: o3d.geometry.PointCloud,
                                 voxel_size: float) -> Tuple[np.ndarray, float]:
    total_t0 = time.time()
    T0, info = teaser_registration(source_pcd, target_pcd, voxel_size)
    if not info.get('success', False):
        print("    ❌ TEASER 失败，返回单位矩阵")
        return np.eye(4), time.time() - total_t0

    print("\n--- 步骤 2: ICP 精配 ---")
    if not source_pcd.has_normals():
        source_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
    if not target_pcd.has_normals():
        target_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))

    dist_th = voxel_size * 0.4
    icp = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd, dist_th, T0,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
    )
    print(f"    > ICP 完成: fitness={icp.fitness:.4f}, rmse={icp.inlier_rmse:.4f}")
    return icp.transformation, time.time() - total_t0
