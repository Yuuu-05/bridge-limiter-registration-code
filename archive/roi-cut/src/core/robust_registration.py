# src/core/robust_registration.py
"""
基于法向量一致性和几何约束的鲁棒配准，抑制镜像解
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
    
    Args:
        yolo_boxes: YOLO检测框
        camera_intrinsics: 相机内参
        
    Returns:
        camera_location: 相机位置 (3,)
    """
    # 简化估计：假设相机在检测目标前方
    # 实际应用中可以用更精确的相机位姿估计
    camera_location = np.array([0.0, 0.0, -2.0])  # 相机在Z轴负方向2米处
    return camera_location


def estimate_initial_transform_from_centroids(source_pcd: o3d.geometry.PointCloud,
                                            target_pcd: o3d.geometry.PointCloud) -> np.ndarray:
    """
    基于质心对齐估计初始变换矩阵
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        
    Returns:
        initial_transform: 4x4初始变换矩阵
    """
    print("    > 基于质心对齐估计初始变换...")
    
    # 计算两个点云的质心
    source_center = np.asarray(source_pcd.get_center())
    target_center = np.asarray(target_pcd.get_center())
    
    # 计算平移向量
    translation = target_center - source_center
    
    print(f"    > 源点云质心: {source_center}")
    print(f"    > 目标点云质心: {target_center}")
    print(f"    > 估计平移: {translation}")
    
    # 创建初始变换矩阵（仅平移，不旋转）
    initial_transform = np.eye(4)
    initial_transform[:3, 3] = translation
    
    return initial_transform


def estimate_initial_transform_multi_trials(source_pcd: o3d.geometry.PointCloud,
                                          target_pcd: o3d.geometry.PointCloud,
                                          voxel_size: float) -> np.ndarray:
    """
    改进的初始变换估计：尝试多个初始位置，选择最佳的一个
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        voxel_size: 体素大小
        
    Returns:
        best_transform: 最佳的4x4初始变换矩阵
    """
    print("    > 多试验初始变换估计...")
    
    # 计算基本的质心对齐
    source_center = np.asarray(source_pcd.get_center())
    target_center = np.asarray(target_pcd.get_center())
    base_translation = target_center - source_center
    
    # 计算点云的包围盒，用于确定偏移范围
    source_bbox = source_pcd.get_axis_aligned_bounding_box()
    target_bbox = target_pcd.get_axis_aligned_bounding_box()
    source_extent = source_bbox.get_extent()
    target_extent = target_bbox.get_extent()
    
    # 扩大搜索范围（从30%增加到50%）
    search_range_x = max(source_extent[0], target_extent[0]) * 0.5  # X方向搜索范围增大到50%
    search_range_y = max(source_extent[1], target_extent[1]) * 0.3  # Y方向搜索范围增大到30%
    
    # 创建更密集的搜索网格
    offsets = []
    
    # 添加原始质心对齐
    offsets.append(np.array([0, 0, 0]))
    
    # X方向的密集搜索（更多步长）
    x_steps = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1.0]
    for x_factor in x_steps:
        offsets.append(np.array([search_range_x * x_factor, 0, 0]))
    
    # Y方向的搜索
    y_steps = [-1.0, -0.5, 0.5, 1.0]
    for y_factor in y_steps:
        offsets.append(np.array([0, search_range_y * y_factor, 0]))
    
    # 组合方向的搜索（对角线）
    for x_factor in [-1.0, -0.7, -0.4, 0.4, 0.7, 1.0]:
        for y_factor in [-0.7, -0.3, 0.3, 0.7]:
            offsets.append(np.array([search_range_x * x_factor, search_range_y * y_factor, 0]))
    
    # 特别关注左侧偏移（因为用户提到需要让黄色模型靠左）
    for x_factor in [-1.2, -1.5]:
        offsets.append(np.array([search_range_x * x_factor, 0, 0]))
    
    best_transform = None
    best_fitness = -1.0
    best_offset = None
    
    print(f"    > 尝试 {len(offsets)} 个初始位置（密集网格搜索）...")
    print(f"    > 搜索范围: X方向 ±{search_range_x:.3f}m（扩大到50%）, Y方向 ±{search_range_y:.3f}m（扩大到30%）")
    
    for i, offset in enumerate(offsets):
        # 创建变换矩阵
        transform = np.eye(4)
        transform[:3, 3] = base_translation + offset
        
        # 应用变换
        source_transformed = copy.deepcopy(source_pcd).transform(transform)
        
        # 使用更严格的评估（较小的阈值，更准确）
        evaluation = o3d.pipelines.registration.evaluate_registration(
            source_transformed, target_pcd, voxel_size * 1.5
        )
        
        # 计算最近邻点的平均距离（更准确的配准质量指标）
        src_points = np.asarray(source_transformed.points)
        tgt_points = np.asarray(target_pcd.points)
        
        if len(src_points) > 0 and len(tgt_points) > 0:
            # 建立KD树
            tgt_tree = o3d.geometry.KDTreeFlann(target_pcd)
            
            # 计算每个源点到最近目标点的距离
            distances = []
            for point in src_points[::10]:  # 采样以加快计算
                [_, idx, dist] = tgt_tree.search_knn_vector_3d(point, 1)
                distances.append(np.sqrt(dist[0]))
            
            mean_distance = np.mean(distances)
            median_distance = np.median(distances)
        else:
            mean_distance = float('inf')
            median_distance = float('inf')
        
        # 简化输出，只在前10个位置打印详细信息
        if i < 10:
            print(f"    > 位置 {i+1}: 偏移={offset}")
            print(f"      fitness={evaluation.fitness:.4f}, rmse={evaluation.inlier_rmse:.4f}")
            print(f"      平均最近邻距离={mean_distance:.4f}, 中位数距离={median_distance:.4f}")
        
        # 使用更严格的评分方法：降低距离阈值
        if median_distance < voxel_size * 1.5:  # 更严格的距离阈值
            # 归一化距离到0-1范围
            normalized_dist = min(median_distance / (voxel_size * 2), 1.0)
            # 综合分数：距离权重0.7，fitness权重0.3（更重视距离）
            combined_score = (1 - normalized_dist) * 0.7 + evaluation.fitness * 0.3
        elif median_distance < voxel_size * 3:  # 中等距离
            normalized_dist = min(median_distance / (voxel_size * 4), 1.0)
            combined_score = (1 - normalized_dist) * 0.5 + evaluation.fitness * 0.2
        else:
            # 距离太大，评分很低
            combined_score = evaluation.fitness * 0.1
        
        if i < 10:
            print(f"      综合评分: {combined_score:.4f}")
        
        # 记录最佳结果（基于综合评分）
        if i == 0 or combined_score > best_fitness:
            best_fitness = combined_score
            best_transform = transform
            best_offset = offset
    
    print(f"    > 最佳初始位置: 偏移={best_offset}, 综合评分={best_fitness:.4f}")
    
    # 如果所有位置的fitness都很低，返回原始质心对齐
    if best_fitness < 0.1:
        print("    ⚠️ 所有位置的评分都较低，使用原始质心对齐")
        transform = np.eye(4)
        transform[:3, 3] = base_translation
        return transform
    
    # 确保返回值不为None
    if best_transform is None:
        transform = np.eye(4)
        transform[:3, 3] = base_translation
        return transform
        
    return best_transform


def evaluate_registration_quality(source_pcd: o3d.geometry.PointCloud,
                                target_pcd: o3d.geometry.PointCloud,
                                transform: np.ndarray,
                                voxel_size: float) -> Tuple[float, float]:
    """
    评估配准质量
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        transform: 变换矩阵
        voxel_size: 体素大小
        
    Returns:
        fitness: 配准适应度
        rmse: 均方根误差
    """
    # 应用变换
    source_transformed = copy.deepcopy(source_pcd).transform(transform)
    
    # 评估配准质量
    evaluation = o3d.pipelines.registration.evaluate_registration(
        source_transformed, target_pcd, voxel_size * 1.5
    )
    
    return evaluation.fitness, evaluation.inlier_rmse


def orient_normals_consistently(source_pcd: o3d.geometry.PointCloud,
                               target_pcd: o3d.geometry.PointCloud,
                               camera_location: np.ndarray,
                               voxel_size: float) -> None:
    """
    一致化法向量方向，抑制镜像解
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        camera_location: 相机位置
        voxel_size: 体素大小
    """
    print("    > 估计和定向法向量...")
    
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


def force_proper_rotation(transform: np.ndarray) -> np.ndarray:
    """
    强制旋转矩阵为正交且右手系（det(R) = +1），拒绝反射
    
    Args:
        transform: 4x4变换矩阵
        
    Returns:
        corrected_transform: 修正后的变换矩阵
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
    
    return T

# 依赖更可靠的法向量一致性约束和强制正交右手系来防止镜像解
def robust_ransac_registration(source_pcd: o3d.geometry.PointCloud,
                              target_pcd: o3d.geometry.PointCloud,
                              camera_location: np.ndarray,
                              voxel_size: float) -> Tuple[np.ndarray, float]:
    """
    基于法向一致性约束的鲁棒RANSAC配准
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        camera_location: 相机位置
        voxel_size: 体素大小
        
    Returns:
        transform: 变换矩阵
        total_time: 总耗时
    """
    total_start = time.time()
    
    print("\n--- 鲁棒RANSAC配准（法向一致性约束）---")
    
    # 步骤1：一致化法向量
    orient_normals_consistently(source_pcd, target_pcd, camera_location, voxel_size)
    
    # 步骤2：预处理点云
    print("    > 预处理点云...")
    src_down = source_pcd.voxel_down_sample(voxel_size)
    tgt_down = target_pcd.voxel_down_sample(voxel_size)
    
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
    
    # 步骤3：计算FPFH特征（法向已定向）
    print("    > 计算FPFH特征...")
    radius_feature = voxel_size * 5.0
    src_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        src_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    tgt_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        tgt_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    
    # 步骤4a：改进的初始对齐（使用多试验方法）
    print("    > 步骤4a：改进的初始对齐...")
    initial_transform = estimate_initial_transform_multi_trials(source_pcd, target_pcd, voxel_size)
    
    # 应用初始对齐到下采样点云
    src_down_aligned = copy.deepcopy(src_down).transform(initial_transform)
    
    # 评估初始对齐效果（使用原始点云进行更准确的评估）
    init_fitness, init_rmse = evaluate_registration_quality(source_pcd, target_pcd, initial_transform, voxel_size)
    print(f"    > 初始对齐效果（原始点云）: fitness={init_fitness:.4f}, rmse={init_rmse:.4f}")
    
    # 可视化初始对齐（如果启用）
    if getattr(config, "VISUALIZATION_ENABLED", False):
        print("    > 可视化: 改进的初始对齐结果")
        src_aligned_vis = copy.deepcopy(source_pcd).transform(initial_transform)
        display_pcds([src_aligned_vis, target_pcd], window_title="改进的初始对齐结果")
    
    # 步骤4b：ICP预精化配准
    print("    > 步骤4b：ICP预精化配准...")
    
    try:
        print("    > 开始ICP预精化...")
        
        # 先用简单ICP预精化质心对齐
        pre_icp = o3d.pipelines.registration.registration_icp(
            src_down_aligned, tgt_down,
            max_correspondence_distance=voxel_size * 3.0,
            init=np.eye(4),
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20)
        )
        
        pre_refined_transform = pre_icp.transformation @ initial_transform
        pre_fitness, pre_rmse = evaluate_registration_quality(source_pcd, target_pcd, pre_refined_transform, voxel_size)
        
        print(f"    ✅ ICP预精化完成: fitness={pre_fitness:.4f}, rmse={pre_rmse:.4f}")
        
        # 更新结果结构
        ransac_result = ICPResult(pre_refined_transform, pre_fitness, pre_rmse)
        
    except Exception as e:
        print(f"    ❌ ICP预精化失败: {e}")
        print("    > 使用初始对齐作为备用...")
        
        # 创建基于初始对齐的结果结构  
        ransac_result = ICPResult(initial_transform, init_fitness, init_rmse)
    
    # 可视化ICP预精化结果（如果启用）
    if getattr(config, "VISUALIZATION_ENABLED", False):
        print("    > 可视化: ICP预精化配准结果")
        src_icp = copy.deepcopy(source_pcd).transform(ransac_result.transformation)
        display_pcds([src_icp, target_pcd], window_title="ICP预精化配准结果")
    
    # 步骤5：强制正交右手系
    transform = force_proper_rotation(ransac_result.transformation)
    
    # 步骤6：Point-to-Plane ICP精化（对朝向更敏感）
    print("    > Point-to-Plane ICP精化...")
    
    # 确保原始点云有法向量
    if not source_pcd.has_normals():
        orient_normals_consistently(source_pcd, target_pcd, camera_location, voxel_size)
    
    icp_result = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd, 
        max_correspondence_distance=voxel_size * 1.0,
        init=transform,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
    )
    
    print(f"    > ICP完成: fitness={icp_result.fitness:.4f}, rmse={icp_result.inlier_rmse:.4f}")
    
    # 最终强制正交性检查
    final_transform = force_proper_rotation(icp_result.transformation)
    
    print("    ✅ 配准完成，使用改进的多试验初始对齐")
    
    total_time = time.time() - total_start
    return final_transform, total_time


def robust_registration_with_yolo_guidance(source_pcd: o3d.geometry.PointCloud,
                                          target_pcd: o3d.geometry.PointCloud,
                                          yolo_boxes: np.ndarray,
                                          camera_intrinsics: o3d.camera.PinholeCameraIntrinsic,
                                          voxel_size: float) -> Tuple[np.ndarray, float]:
    """
    YOLO引导的鲁棒配准主函数
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        yolo_boxes: YOLO检测框
        camera_intrinsics: 相机内参
        voxel_size: 体素大小
        
    Returns:
        transform: 最终变换矩阵
        total_time: 总耗时
    """
    print("\n--- YOLO引导的鲁棒配准 ---")
    
    # 估计相机位置
    camera_location = estimate_camera_location_from_yolo(yolo_boxes, camera_intrinsics)
    print(f"    > 估计相机位置: {camera_location}")
    
    # 执行鲁棒配准
    transform, total_time = robust_ransac_registration(
        source_pcd, target_pcd, camera_location, voxel_size
    )
    
    # 可视化结果
    if getattr(config, "VISUALIZATION_ENABLED", False):
        print("    > 可视化: 鲁棒配准结果")
        source_transformed = copy.deepcopy(source_pcd).transform(transform)
        display_pcds([source_transformed, target_pcd], window_title="鲁棒配准结果")
    
    return transform, total_time
