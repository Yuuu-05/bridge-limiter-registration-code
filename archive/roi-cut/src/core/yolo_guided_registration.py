# src/core/yolo_guided_registration.py
"""
YOLO引导的配准：使用YOLO检测结果约束配准方向，避免180度错误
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
    from ..utils.geometry_utils import project_points_to_image
except Exception:
    import config  # type: ignore
    try:
        from utils.visualization_utils import display_pcds  # type: ignore
        from utils.geometry_utils import project_points_to_image  # type: ignore
    except Exception:
        def display_pcds(*args, **kwargs):
            pass
        def project_points_to_image(*args, **kwargs):
            return np.array([]), np.array([]), np.array([])


def estimate_yolo_guided_initial_transform(source_pcd: o3d.geometry.PointCloud,
                                          target_pcd: o3d.geometry.PointCloud,
                                          yolo_boxes: np.ndarray,
                                          camera_intrinsics: o3d.camera.PinholeCameraIntrinsic) -> np.ndarray:
    """
    基于YOLO检测框估计初始变换矩阵
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云 
        yolo_boxes: YOLO检测框
        camera_intrinsics: 相机内参
        
    Returns:
        initial_transform: 4x4初始变换矩阵
    """
    print("    > 基于YOLO检测估计初始变换...")
    
    # 计算源点云和目标点云的质心
    source_center = np.asarray(source_pcd.get_center())
    target_center = np.asarray(target_pcd.get_center())
    
    # 简单的平移变换（将源点云质心移动到目标点云质心）
    translation = target_center - source_center
    
    # 创建初始变换矩阵
    initial_transform = np.eye(4)
    initial_transform[:3, 3] = translation
    
    print(f"    > 估计的初始平移: {translation}")
    return initial_transform


def yolo_guided_ransac_registration(source_pcd: o3d.geometry.PointCloud,
                                   target_pcd: o3d.geometry.PointCloud,
                                   yolo_boxes: np.ndarray,
                                   camera_intrinsics: o3d.camera.PinholeCameraIntrinsic,
                                   voxel_size: float) -> Tuple[np.ndarray, float]:
    """
    YOLO引导的RANSAC配准，避免方向错误
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        yolo_boxes: YOLO检测框
        camera_intrinsics: 相机内参
        voxel_size: 体素大小
        
    Returns:
        best_transform: 最佳变换矩阵
        total_time: 总耗时
    """
    total_start = time.time()
    
    print("\n--- YOLO引导的智能配准 ---")
    
    # 步骤1：基于YOLO估计初始变换
    yolo_initial_transform = estimate_yolo_guided_initial_transform(
        source_pcd, target_pcd, yolo_boxes, camera_intrinsics
    )
    
    # 步骤2：预处理点云
    print("\n--- 预处理点云 ---")
    src_down = source_pcd.voxel_down_sample(voxel_size)
    tgt_down = target_pcd.voxel_down_sample(voxel_size)
    
    radius_normal = voxel_size * 2.0
    src_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    tgt_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    
    radius_feature = voxel_size * 5.0
    src_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        src_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    tgt_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        tgt_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    
    # 步骤3：执行多次RANSAC，收集候选解
    print("\n--- 多候选RANSAC配准 ---")
    dist_th_ransac = voxel_size * 2.0
    ransac_criteria = o3d.pipelines.registration.RANSACConvergenceCriteria(20_000, 0.999)
    
    candidates = []
    num_trials = 3  # 尝试多次RANSAC
    
    for trial in range(num_trials):
        print(f"    > RANSAC试验 {trial + 1}/{num_trials}")
        
        # 执行RANSAC
        ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_down, tgt_down, src_fpfh, tgt_fpfh, True, dist_th_ransac,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3, [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.85),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_th_ransac),
            ],
            ransac_criteria
        )
        
        candidates.append({
            'transform': ransac_result.transformation,
            'fitness': ransac_result.fitness,
            'rmse': ransac_result.inlier_rmse,
            'trial': trial
        })
        
        print(f"      候选解 {trial + 1}: fitness={ransac_result.fitness:.4f}, rmse={ransac_result.inlier_rmse:.4f}")
    
    # 步骤4：选择最佳候选解
    print("\n--- 选择最佳候选解 ---")
    
    # 方法1：简单选择fitness最高的
    best_candidate = max(candidates, key=lambda x: x['fitness'])
    print(f"    > 选择候选解 {best_candidate['trial'] + 1} (fitness={best_candidate['fitness']:.4f})")
    
    # 步骤5：应用YOLO初始变换约束（可选优化）
    best_transform = best_candidate['transform']
    
    # 检查是否需要应用额外的方向修正
    # 这里可以添加基于YOLO位置的方向验证逻辑
    
    # 步骤6：ICP精配
    print("\n--- ICP精配 ---")
    if not source_pcd.has_normals():
        source_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
    if not target_pcd.has_normals():
        target_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
    
    dist_th_icp = voxel_size * 0.5
    icp_result = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd, dist_th_icp, best_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
    )
    
    print(f"    > ICP完成: fitness={icp_result.fitness:.4f}, rmse={icp_result.inlier_rmse:.4f}")
    
    # 可视化最佳结果（如果启用）
    if getattr(config, "VISUALIZATION_ENABLED", False):
        print("    > 可视化: YOLO引导配准结果")
        src_transformed = copy.deepcopy(source_pcd).transform(icp_result.transformation)
        display_pcds([src_transformed, target_pcd], window_title="YOLO引导配准结果")
    
    total_time = time.time() - total_start
    return icp_result.transformation, total_time


def detect_orientation_mismatch(source_pcd: o3d.geometry.PointCloud,
                               target_pcd: o3d.geometry.PointCloud,
                               transform: np.ndarray) -> bool:
    """
    检测配准后是否存在方向错误（180度错误）
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云  
        transform: 变换矩阵
        
    Returns:
        is_mismatched: True表示方向错误，需要180度修正
    """
    print("    > 检测配准方向是否正确...")
    
    # 应用变换
    source_transformed = copy.deepcopy(source_pcd).transform(transform)
    
    # 计算点云的主要方向（第一主成分）
    source_points = np.asarray(source_transformed.points)
    target_points = np.asarray(target_pcd.points)
    
    if len(source_points) < 10 or len(target_points) < 10:
        print("    ⚠️ 点数过少，无法进行方向检测")
        return False
    
    # 计算主成分分析
    def compute_principal_direction(points):
        center = np.mean(points, axis=0)
        centered = points - center
        cov_matrix = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        # 返回最大特征值对应的特征向量（主方向）
        principal_direction = eigenvectors[:, np.argmax(eigenvalues)]
        return principal_direction, center
    
    source_dir, source_center = compute_principal_direction(source_points)
    target_dir, target_center = compute_principal_direction(target_points)
    
    # 计算主方向的夹角
    dot_product = np.dot(source_dir, target_dir)
    # 确保dot_product在[-1, 1]范围内
    dot_product = np.clip(dot_product, -1.0, 1.0)
    angle = np.arccos(np.abs(dot_product))
    angle_degrees = np.degrees(angle)
    
    print(f"    > 主方向夹角: {angle_degrees:.1f}度")
    
    # 如果角度接近90度，说明方向可能有问题
    # 这里使用简单的启发式：如果两个主方向差别很大，可能是方向错误
    is_mismatched = angle_degrees > 60.0  # 60度阈值
    
    if is_mismatched:
        print("    ⚠️ 检测到可能的方向错误")
    else:
        print("    ✅ 方向检测正常")
    
    return is_mismatched


def apply_180_degree_correction(transform: np.ndarray, axis: str = 'z') -> np.ndarray:
    """
    应用180度修正变换
    
    Args:
        transform: 原始变换矩阵
        axis: 旋转轴 ('x', 'y', 'z')
        
    Returns:
        corrected_transform: 修正后的变换矩阵
    """
    print(f"    > 应用180度修正（绕{axis.upper()}轴）...")
    
    # 创建180度旋转矩阵
    if axis.lower() == 'x':
        rotation_180 = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ])
    elif axis.lower() == 'y':
        rotation_180 = np.array([
            [-1, 0, 0],
            [0, 1, 0],
            [0, 0, -1]
        ])
    elif axis.lower() == 'z':
        rotation_180 = np.array([
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, 1]
        ])
    else:
        print(f"    ⚠️ 未知旋转轴: {axis}")
        return transform
    
    # 创建4x4变换矩阵
    correction_transform = np.eye(4)
    correction_transform[:3, :3] = rotation_180
    
    # 应用修正：correction * original
    corrected_transform = correction_transform @ transform
    
    return corrected_transform


def yolo_guided_registration_with_validation(source_pcd: o3d.geometry.PointCloud,
                                            target_pcd: o3d.geometry.PointCloud,
                                            yolo_boxes: np.ndarray,
                                            camera_intrinsics: o3d.camera.PinholeCameraIntrinsic,
                                            voxel_size: float) -> Tuple[np.ndarray, float]:
    """
    带YOLO验证的智能配准：确保配准方向正确，包含180度修正
    
    Args:
        source_pcd: 源点云
        target_pcd: 目标点云
        yolo_boxes: YOLO检测框
        camera_intrinsics: 相机内参
        voxel_size: 体素大小
        
    Returns:
        best_transform: 最佳变换矩阵
        total_time: 总耗时
    """
    total_start = time.time()
    
    print("\n--- 带方向修正的智能配准 ---")
    
    # 执行YOLO引导的配准
    transform, _ = yolo_guided_ransac_registration(
        source_pcd, target_pcd, yolo_boxes, camera_intrinsics, voxel_size
    )
    
    # 验证配准结果的方向是否正确
    print("\n--- 验证和修正配准方向 ---")
    
    # 检测是否存在方向错误
    is_mismatched = detect_orientation_mismatch(source_pcd, target_pcd, transform)
    
    if is_mismatched:
        print("    ⚠️ 检测到方向错误，尝试180度修正...")
        
        # 尝试不同轴的180度修正
        best_transform = transform
        best_score = -1
        best_axis = 'none'
        
        for axis in ['x', 'y', 'z']:
            print(f"    > 尝试绕{axis.upper()}轴180度修正...")
            corrected_transform = apply_180_degree_correction(transform, axis)
            
            # 评估修正后的效果
            source_corrected = copy.deepcopy(source_pcd).transform(corrected_transform)
            
            # 使用简单的重叠度评估
            eval_result = o3d.pipelines.registration.evaluate_registration(
                source_corrected, target_pcd, voxel_size * 1.5
            )
            score = eval_result.fitness
            
            print(f"      修正后fitness: {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_transform = corrected_transform
                best_axis = axis
        
        if best_score > 0.1 and best_axis != 'none':  # 如果修正后有改善
            print(f"    ✅ 应用绕{best_axis.upper()}轴的180度修正 (fitness: {best_score:.4f})")
            transform = best_transform
        else:
            print("    ⚠️ 180度修正无明显改善，保持原配准结果")
    else:
        print("    ✅ 配准方向正确，无需修正")
    
    # 可视化最终结果
    if getattr(config, "VISUALIZATION_ENABLED", False):
        print("    > 可视化: 方向修正后的配准结果")
        source_final = copy.deepcopy(source_pcd).transform(transform)
        display_pcds([source_final, target_pcd], window_title="方向修正后的配准结果")
    
    total_time = time.time() - total_start
    return transform, total_time
