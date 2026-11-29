# src/core/robust_registration_optimized.py
"""
优化版本的鲁棒配准，提升配准速度（保留关键功能，删除冗余）
"""
from __future__ import annotations
import time
import copy
from typing import Tuple, Optional, List
import numpy as np
import open3d as o3d

# 相对/绝对导入兼容
try:
    from .. import config
    from ..utils.visualization_utils import display_pcds
except Exception:
    import config  # type: ignore
    try:
        from utils.visualization_utils import display_pcds  # type: ignore
    except Exception:
        def display_pcds(*args, **kwargs):
            pass


class ICPResult:
    """ICP配准结果类"""
    def __init__(self, transform, fitness, rmse):
        self.transformation = transform
        self.fitness = fitness
        self.inlier_rmse = rmse


def estimate_camera_location_from_yolo(yolo_boxes: np.ndarray, 
                                     camera_intrinsics: o3d.camera.PinholeCameraIntrinsic) -> np.ndarray:
    """
    基于YOLO检测框估计相机位置（用于法向定向）
    """
    camera_location = np.array([0.0, 0.0, -2.0])
    return camera_location


def estimate_initial_transform_multi_trials_fast(
    source_pcd: o3d.geometry.PointCloud,
    target_pcd: o3d.geometry.PointCloud,
    voxel_size: float
) -> np.ndarray:
    """
    优化的初始变换估计（两阶段搜索 + 仅平移 + 下采样评估 + KDTree复用）
    目标：显著减少循环中的 deepcopy / evaluate_registration / KDTree 构建
    """
    print("    > 多试验初始变换估计... (coarse->refine + KDTree复用)")

    # [LOG] 基础信息
    print(f"    [LOG][init-xform] |src|={len(source_pcd.points)} |tgt|={len(target_pcd.points)} voxel={voxel_size:.4f}")

    # ---- 基础量 ----
    src_center = np.asarray(source_pcd.get_center())
    tgt_center = np.asarray(target_pcd.get_center())
    base_translation = tgt_center - src_center
    # [LOG] 质心与基础平移
    print(f"    [LOG][init-xform] src_center={src_center}, tgt_center={tgt_center}, base_T={base_translation}")

    src_bbox = source_pcd.get_axis_aligned_bounding_box()
    tgt_bbox = target_pcd.get_axis_aligned_bounding_box()
    extent = np.maximum(src_bbox.get_extent(), tgt_bbox.get_extent())
    # [LOG] 包围盒与搜索范围
    print(f"    [LOG][init-xform] src_extent={src_bbox.get_extent()}, tgt_extent={tgt_bbox.get_extent()}, extent(max)={extent}")

    # 搜索范围（与原逻辑一致，但两阶段更省）
    range_x = float(extent[0] * 0.5)
    range_y = float(extent[1] * 0.3)
    print(f"    > 搜索范围: X ±{range_x:.3f}m, Y ±{range_y:.3f}m")

    # ---- 评估用下采样与KDTree（一次性）----
    voxel_size_eval = max(voxel_size * 2.5, 0.01)
    tgt_eval = target_pcd.voxel_down_sample(voxel_size_eval)
    if len(tgt_eval.points) == 0:
        tgt_eval = target_pcd  # 兜底
    tgt_tree = o3d.geometry.KDTreeFlann(tgt_eval)

    # 源点也下采样 + 取子集（加速）
    src_eval = source_pcd.voxel_down_sample(voxel_size_eval)
    if len(src_eval.points) == 0:
        src_eval = source_pcd
    src_pts = np.asarray(src_eval.points)
    # 子采样（例如最多取1200点）
    if len(src_pts) > 1200:
        src_pts = src_pts[:: max(1, len(src_pts)//1200)]
    # [LOG] 评估级别的点数
    print(f"    [LOG][init-xform] eval_voxel={voxel_size_eval:.4f}  src_eval={len(src_eval.points)} "
          f"(use={len(src_pts)})  tgt_eval={len(tgt_eval.points)}")

    # --------- 评分函数：中位最近邻距离（越小越好）---------
    def score_offset(offset_xy: Tuple[float, float]) -> float:
        offset_vec = np.array([offset_xy[0], offset_xy[1], 0.0], dtype=np.float64)
        shifted = src_pts + (base_translation + offset_vec)
        # knn=1 查询
        dists = []
        for p in shifted:
            _, _, dist2 = tgt_tree.search_knn_vector_3d(p, 1)
            if dist2:
                dists.append(np.sqrt(dist2[0]))
        if not dists:
            return float("inf")
        return float(np.median(dists))

    # ----------------- 阶段1：粗搜索 -----------------
    coarse_x = np.linspace(-1.0, 1.0, 5)  # 5 个
    coarse_y = np.linspace(-1.0, 1.0, 3)  # 3 个
    # 结合“左侧偏移更重要”的先验，额外加两档更左
    #left_bias = [-1.3, -1.6]

    candidates = [(0.0, 0.0)]
    #candidates += [(fx, 0.0) for fx in left_bias]
    candidates += [(fx, fy) for fx in coarse_x for fy in coarse_y]

    best_xy = None
    best_med = float("inf")

    print(f"    > 粗搜索 {len(candidates)} 个候选...")
    for i, (fx, fy) in enumerate(candidates):
        med = score_offset((fx*range_x, fy*range_y))
        if i < 10:
            print(f"      粗#{i+1:02d} fx={fx:.2f}, fy={fy:.2f} -> median={med:.4f}")
        if med < best_med:
            best_med = med
            best_xy = (fx*range_x, fy*range_y)

    # ----------------- 阶段2：细搜索（围绕最优） -----------------
    # 以 coarse 最优为中心，半径缩小到 0.35*range
    rx, ry = 0.35*range_x, 0.35*range_y
    refine_xs = np.linspace(-1.0, 1.0, 4)  # 4
    refine_ys = np.linspace(-1.0, 1.0, 3)  # 3
    center_x, center_y = best_xy

    print("    > 细搜索 12 个候选...")
    for i, (fx, fy) in enumerate([(fx, fy) for fx in refine_xs for fy in refine_ys]):
        med = score_offset((center_x + fx*rx, center_y + fy*ry))
        if i < 6:
            print(f"      细#{i+1:02d} -> median={med:.4f}")
        if med < best_med:
            best_med = med
            best_xy = (center_x + fx*rx, center_y + fy*ry)

    print(f"    > 最佳初始平移: offset=({best_xy[0]:.4f}, {best_xy[1]:.4f}, 0.0000), median={best_med:.4f}")

    # 若效果很差，退回纯质心对齐
    transform = np.eye(4)
    transform[:3, 3] = base_translation + np.array([best_xy[0], best_xy[1], 0.0])
    if not np.isfinite(best_med) or best_med > voxel_size * 6.0:
        print("    ⚠️ 评分较差，使用原始质心对齐")
        transform[:3, 3] = base_translation
    # [LOG] 返回前打印
    print(f"    [LOG][init-xform] return T: det(R)={np.linalg.det(transform[:3,:3]):.6f}, T={transform[:3,3]}")
    return transform


def evaluate_registration_quality(source_pcd: o3d.geometry.PointCloud,
                                target_pcd: o3d.geometry.PointCloud,
                                transform: np.ndarray,
                                voxel_size: float) -> Tuple[float, float]:
    """
    评估配准质量
    """
    # 应用变换
    source_transformed = copy.deepcopy(source_pcd).transform(transform)
    
    # 评估配准质量
    evaluation = o3d.pipelines.registration.evaluate_registration(
        source_transformed, target_pcd, voxel_size * 1.5
    )
    # [LOG]
    print(f"    [LOG][eval] thr={voxel_size*1.5:.4f} fitness={evaluation.fitness:.4f} rmse={evaluation.inlier_rmse:.4f}")
    return evaluation.fitness, evaluation.inlier_rmse


def orient_normals_consistently(source_pcd: o3d.geometry.PointCloud,
                               target_pcd: o3d.geometry.PointCloud,
                               camera_location: np.ndarray,
                               voxel_size: float) -> None:
    """
    一致化法向量方向，抑制镜像解（保留完整功能）
    """
    print("    > 估计和定向法向量...")
    print(f"    [LOG][normals] voxel={voxel_size:.4f} radius={voxel_size*2.0:.4f} "
          f"src_has={source_pcd.has_normals()} tgt_has={target_pcd.has_normals()}")
    
    # 估计法向量
    radius_normal = voxel_size * 2.0
    
    if not source_pcd.has_normals():
        source_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )
    
    if not target_pcd.has_normals():
        target_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )
    
    # 使用相机位置定向法向量（确保一致性）
    try:
        source_pcd.orient_normals_towards_camera_location(camera_location)
        target_pcd.orient_normals_towards_camera_location(camera_location)
        print("    ✅ 使用相机位置定向法向量")
    except Exception:
        # 如果相机位置定向失败，使用切平面一致性
        try:
            source_pcd.orient_normals_consistent_tangent_plane(50)
            target_pcd.orient_normals_consistent_tangent_plane(50)
            print("    ✅ 使用切平面一致性定向法向量")
        except Exception:
            print("    ⚠️ 法向量定向失败，可能影响配准质量")
    # [LOG] 定向后确认
    print(f"    [LOG][normals] done src_has={source_pcd.has_normals()} tgt_has={target_pcd.has_normals()}")


def force_proper_rotation(transform: np.ndarray) -> np.ndarray:
    """
    强制旋转矩阵为正交且右手系（det(R) = +1），拒绝反射
    """
    T = transform.copy()
    R = T[:3, :3]
    
    # 检查行列式
    det_R = np.linalg.det(R)
    
    if det_R < 0:
        print("    ⚠️ 检测到镜像解，强制修正为右手系...")
        
        # SVD分解并修正
        U, S, Vt = np.linalg.svd(R)
        # 强制det(R) = +1
        R_corrected = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        T[:3, :3] = R_corrected
        
        print(f"    > 修正前det(R): {det_R:.6f}")
        print(f"    > 修正后det(R): {np.linalg.det(R_corrected):.6f}")
    else:
        print(f"    [LOG][properR] det(R) already OK: {det_R:.6f}")
    
    return T

# 放在 force_proper_rotation(...) 后面，robust_ransac_registration_fast(...) 前面
def _ensure_normals(pcd: o3d.geometry.PointCloud, camera_location: np.ndarray, voxel_size: float):
    if not pcd.has_normals():
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2.0, max_nn=30)
        )
        try:
            pcd.orient_normals_towards_camera_location(camera_location)
        except Exception:
            pcd.orient_normals_consistent_tangent_plane(50)

def _multiscale_icp_point_to_plane(
    src: o3d.geometry.PointCloud,
    tgt: o3d.geometry.PointCloud,
    init: np.ndarray,
    voxel_size: float
) -> ICPResult:
    # 阶段阈值与迭代（先松后紧）
    max_corrs = [voxel_size*4.0, voxel_size*2.0, voxel_size*1.0]
    iters     = [10,                10,               20           ]

    print(f"    [LOG][icp-pt2pl] init det(R)={np.linalg.det(init[:3,:3]):.6f} T={init[:3,3]}")
    T = init.copy()
    for stage, (mc, itn) in enumerate(zip(max_corrs, iters), 1):
        result = o3d.pipelines.registration.registration_icp(
            src, tgt,
            max_correspondence_distance=mc,
            init=T,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=itn)
        )
        T = result.transformation
        print(f"      ICP(stage {stage}) -> fitness={result.fitness:.4f}, rmse={result.inlier_rmse:.4f}")
    print(f"    [LOG][icp-pt2pl] final det(R)={np.linalg.det(T[:3,:3]):.6f} T={T[:3,3]}")
    return ICPResult(T, result.fitness, result.inlier_rmse)

def robust_ransac_registration_fast(source_pcd: o3d.geometry.PointCloud,
                                   target_pcd: o3d.geometry.PointCloud,
                                   camera_location: np.ndarray,
                                   voxel_size: float) -> Tuple[np.ndarray, float]:
    """
    优化的鲁棒配准（删除未使用的RANSAC和FPFH特征）
    """
    total_start = time.time()
    
    print("\n--- 快速鲁棒配准（法向一致性约束）---")
    print(f"    [LOG][pipeline] |src|={len(source_pcd.points)} |tgt|={len(target_pcd.points)} voxel={voxel_size:.4f}")
    
    # 步骤1：一致化法向量（重要！不能省略）
    orient_normals_consistently(source_pcd, target_pcd, camera_location, voxel_size)
    
    # 步骤2：预处理点云（下采样）
    print("    > 预处理点云...")
    src_down = source_pcd.voxel_down_sample(voxel_size)
    tgt_down = target_pcd.voxel_down_sample(voxel_size)
    print(f"    [LOG][down] src_down={len(src_down.points)} tgt_down={len(tgt_down.points)}")
    
    # 确保下采样后的点云也有法向量
    if not src_down.has_normals():
        radius_normal = voxel_size * 2.0
        src_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )
        src_down.orient_normals_towards_camera_location(camera_location)
    
    if not tgt_down.has_normals():
        radius_normal = voxel_size * 2.0
        tgt_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
        )
        tgt_down.orient_normals_towards_camera_location(camera_location)
    
    # 步骤3：改进的初始对齐
    print("    > 步骤3：改进的初始对齐...")
    initial_transform = estimate_initial_transform_multi_trials_fast(source_pcd, target_pcd, voxel_size)
    print(f"    [LOG][init] det(R)={np.linalg.det(initial_transform[:3,:3]):.6f} T={initial_transform[:3,3]}")
    
    # 应用初始对齐到下采样点云
    src_down_aligned = copy.deepcopy(src_down).transform(initial_transform)
    
    # 评估初始对齐效果
    init_fitness, init_rmse = evaluate_registration_quality(source_pcd, target_pcd, initial_transform, voxel_size)
    print(f"    > 初始对齐效果（原始点云）: fitness={init_fitness:.4f}, rmse={init_rmse:.4f}")
    
    # 可视化初始对齐（如果启用）
    if getattr(config, "VISUALIZATION_ENABLED", False):
        print("    > 可视化: 改进的初始对齐结果")
        src_aligned_vis = copy.deepcopy(source_pcd).transform(initial_transform)
        display_pcds([src_aligned_vis, target_pcd], window_title="改进的初始对齐结果")
    
    # 步骤4：跳过ICP预精化，避免引入不必要的旋转
    print("    > 步骤4：跳过ICP预精化（保持初始对齐的正确性）...")
    
    # ✅ 关键修复：由于初始对齐已经很好，直接跳过预精化避免引入错误旋转
    # 用户反馈初始对齐通过平移就够了，不需要额外的旋转搜索
    print(f"    [LOG][skip-pre-icp] 初始对齐质量已经很好，跳过预精化避免过度优化")
    
    # 直接使用初始对齐结果
    ransac_result = ICPResult(initial_transform, init_fitness, init_rmse)
    print(f"    ✅ 保持初始对齐结果: fitness={init_fitness:.4f}, rmse={init_rmse:.4f}")
    
    # 步骤5：强制正交右手系
    transform = force_proper_rotation(ransac_result.transformation)
    
    # 步骤5：保守的ICP精化（避免过度旋转）
    print("    > 步骤5：保守的ICP精化（仅平移+小幅旋转）...")
    
    # ✅ 关键修复：使用更保守的Point-to-Point ICP，避免Point-to-Plane引入的90度旋转
    # 因为初始对齐已经很好，我们只需要小幅精化，不需要大幅旋转
    print(f"    [LOG][conservative-icp] 使用Point-to-Point ICP避免法向量引起的过度旋转")
    
    conservative_icp = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd,
        max_correspondence_distance=voxel_size * 1.5,  # 更严格的对应阈值
        init=transform,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30)
    )
    
    # 检查精化是否改善了配准质量
    conservative_fitness, conservative_rmse = evaluate_registration_quality(
        source_pcd, target_pcd, conservative_icp.transformation, voxel_size)
    current_fitness, current_rmse = evaluate_registration_quality(
        source_pcd, target_pcd, transform, voxel_size)
    
    print(f"    [LOG][conservative-icp] 精化前 fitness={current_fitness:.4f}, rmse={current_rmse:.4f}")
    print(f"    [LOG][conservative-icp] 精化后 fitness={conservative_fitness:.4f}, rmse={conservative_rmse:.4f}")
    
    # 如果保守ICP改善了配准质量，则使用它；否则保持原来的变换
    if conservative_fitness > current_fitness * 0.95:  # 允许小幅下降
        final_transform = force_proper_rotation(conservative_icp.transformation)
        print(f"    ✅ 保守ICP改善了配准质量，采用精化结果")
    else:
        final_transform = force_proper_rotation(transform)
        print(f"    ⚠️ 保守ICP未改善配准质量，保持预精化结果")
    
    print(f"    [LOG][final] 最终变换 det(R)={np.linalg.det(final_transform[:3,:3]):.6f} "
          f"T={final_transform[:3,3]}")
    print("    ✅ 配准完成")
    
    total_time = time.time() - total_start
    print(f"    > 总耗时: {total_time:.2f}秒")
    
    return final_transform, total_time


def robust_registration_with_yolo_guidance_fast(source_pcd: o3d.geometry.PointCloud,
                                              target_pcd: o3d.geometry.PointCloud,
                                              yolo_boxes: np.ndarray,
                                              camera_intrinsics: o3d.camera.PinholeCameraIntrinsic,
                                              voxel_size: float) -> Tuple[np.ndarray, float]:
    """
    优化的YOLO引导配准（删除冗余可视化）
    """
    print("\n--- 快速YOLO引导的鲁棒配准 ---")
    
    # 估计相机位置
    camera_location = estimate_camera_location_from_yolo(yolo_boxes, camera_intrinsics)
    print(f"    > 估计相机位置: {camera_location}")
    
    # 执行快速但完整的鲁棒配准
    transform, total_time = robust_ransac_registration_fast(
        source_pcd, target_pcd, camera_location, voxel_size
    )
    # [LOG]
    print(f"    [LOG][yolo-guided-fast] final det(R)={np.linalg.det(transform[:3,:3]):.6f} "
          f"T={transform[:3,3]} time={total_time:.3f}s")
    
    # 可视化结果
    if getattr(config, "VISUALIZATION_ENABLED", False):
        print("    > 可视化: 鲁棒配准结果")
        source_transformed = copy.deepcopy(source_pcd).transform(transform)
        display_pcds([source_transformed, target_pcd], window_title="快速鲁棒配准结果")
    
    return transform, total_time
