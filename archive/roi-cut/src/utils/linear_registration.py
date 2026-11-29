"""
线性连接配准模块
基于限位器检测框的线性连接进行配准，提高配准的稳定性和准确性
"""
import numpy as np
import open3d as o3d
from typing import List, Tuple, Optional, Dict, Any
import cv2
import time
from sklearn.linear_model import RANSACRegressor
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
import os

# 相对/绝对导入兼容
try:
    from .. import config
    from .yolo_utils import get_yolo_boxes_with_confidence
    from .visualization_utils import display_pcds
except Exception:
    import config  # type: ignore
    try:
        from yolo_utils import get_yolo_boxes_with_confidence  # type: ignore
        from visualization_utils import display_pcds  # type: ignore
    except Exception:
        def display_pcds(*args, **kwargs):
            pass

class LinearLimiterMatcher:
    """基于限位器线性连接的匹配器"""
    
    def __init__(self, camera_intrinsics: np.ndarray, camera_extrinsics: Optional[np.ndarray] = None):
        """
        初始化线性匹配器
        
        Args:
            camera_intrinsics: 相机内参矩阵 (3x3)
            camera_extrinsics: 相机外参矩阵 (4x4), 如果为None则假设相机在原点
        """
        self.K = camera_intrinsics
        self.extrinsics = camera_extrinsics if camera_extrinsics is not None else np.eye(4)
        
    def extract_limiter_centers_2d(self, yolo_boxes: np.ndarray, confidences: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        从YOLO检测框中提取限位器中心点（2D）
        
        Args:
            yolo_boxes: YOLO检测框 (N, 4) [x1, y1, x2, y2]
            confidences: 置信度分数 (N,)
            
        Returns:
            centers_2d: 检测框中心点 (N, 2) [u, v]
            weights: 基于置信度的权重 (N,)
        """
        if len(yolo_boxes) == 0:
            return np.empty((0, 2)), np.empty((0,))
            
        # 计算检测框中心点
        centers_2d = np.zeros((len(yolo_boxes), 2))
        centers_2d[:, 0] = (yolo_boxes[:, 0] + yolo_boxes[:, 2]) / 2  # u = (x1 + x2) / 2
        centers_2d[:, 1] = (yolo_boxes[:, 1] + yolo_boxes[:, 3]) / 2  # v = (y1 + y2) / 2
        
        # 基于置信度计算权重，并考虑检测框的大小
        box_areas = (yolo_boxes[:, 2] - yolo_boxes[:, 0]) * (yolo_boxes[:, 3] - yolo_boxes[:, 1])
        area_weights = np.sqrt(box_areas) / np.max(np.sqrt(box_areas))  # 归一化面积权重
        weights = confidences * area_weights
        
        return centers_2d, weights
        
    def fit_linear_structure_2d(self, centers_2d: np.ndarray, weights: np.ndarray, 
                               method: str = 'ransac') -> Dict[str, Any]:
        """
        在2D图像平面拟合线性结构
        
        Args:
            centers_2d: 中心点坐标 (N, 2)
            weights: 点的权重 (N,)
            method: 拟合方法 ['ransac', 'weighted_least_squares', 'polynomial']
            
        Returns:
            line_params: 包含拟合参数的字典
        """
        if len(centers_2d) < 2:
            return {'type': 'none', 'points': centers_2d}
            
        if len(centers_2d) == 2:
            # 只有两个点，直接连线
            return {
                'type': 'line_segment',
                'points': centers_2d,
                'start': centers_2d[0],
                'end': centers_2d[1],
                'direction': centers_2d[1] - centers_2d[0],
                'length': np.linalg.norm(centers_2d[1] - centers_2d[0])
            }
            
        # 多个点的情况，选择拟合方法
        if method == 'ransac':
            return self._fit_ransac_line_2d(centers_2d, weights)
        elif method == 'polynomial':
            return self._fit_polynomial_2d(centers_2d, weights)
        else:  # weighted_least_squares
            return self._fit_weighted_least_squares_2d(centers_2d, weights)
            
    def _fit_ransac_line_2d(self, centers_2d: np.ndarray, weights: np.ndarray) -> Dict[str, Any]:
        """使用RANSAC拟合2D直线"""
        try:
            # 选择主方向（x或y方向变化更大的作为自变量）
            x_range = np.max(centers_2d[:, 0]) - np.min(centers_2d[:, 0])
            y_range = np.max(centers_2d[:, 1]) - np.min(centers_2d[:, 1])
            
            if x_range > y_range:
                # 以x为自变量，y为因变量
                X = centers_2d[:, 0].reshape(-1, 1)
                y = centers_2d[:, 1]
                is_x_major = True
            else:
                # 以y为自变量，x为因变量
                X = centers_2d[:, 1].reshape(-1, 1)
                y = centers_2d[:, 0]
                is_x_major = False
                
            # RANSAC回归
            ransac = RANSACRegressor(
                estimator=None,
                min_samples=2,
                residual_threshold=10.0,  # 像素阈值
                random_state=42,
                max_trials=1000
            )
            
            # 使用权重影响拟合（通过重复采样）
            sample_weights = weights / np.sum(weights) * len(weights)
            weighted_indices = np.repeat(np.arange(len(centers_2d)), 
                                       np.maximum(1, sample_weights.astype(int)))
            
            if len(weighted_indices) > len(centers_2d):
                X_weighted = X[weighted_indices % len(X)]
                y_weighted = y[weighted_indices % len(y)]
            else:
                X_weighted = X
                y_weighted = y
                
            ransac.fit(X_weighted, y_weighted)
            
            # 计算拟合线的参数
            slope = ransac.estimator_.coef_[0]
            intercept = ransac.estimator_.intercept_
            
            # 计算线段的起点和终点
            if is_x_major:
                x_min, x_max = np.min(centers_2d[:, 0]), np.max(centers_2d[:, 0])
                start_point = np.array([x_min, slope * x_min + intercept])
                end_point = np.array([x_max, slope * x_max + intercept])
                line_direction = np.array([1, slope])
            else:
                y_min, y_max = np.min(centers_2d[:, 1]), np.max(centers_2d[:, 1])
                start_point = np.array([slope * y_min + intercept, y_min])
                end_point = np.array([slope * y_max + intercept, y_max])
                line_direction = np.array([slope, 1])
                
            line_direction = line_direction / np.linalg.norm(line_direction)
            
            # 计算内点
            inlier_mask = ransac.inlier_mask_ if hasattr(ransac, 'inlier_mask_') else np.ones(len(centers_2d), dtype=bool)
            
            return {
                'type': 'ransac_line',
                'points': centers_2d,
                'inliers': centers_2d[inlier_mask],
                'outliers': centers_2d[~inlier_mask],
                'start': start_point,
                'end': end_point,
                'direction': line_direction,
                'slope': slope,
                'intercept': intercept,
                'is_x_major': is_x_major,
                'inlier_count': np.sum(inlier_mask),
                'inlier_ratio': np.sum(inlier_mask) / len(centers_2d),
                'length': np.linalg.norm(end_point - start_point)
            }
            
        except Exception as e:
            print(f"    ⚠️ RANSAC拟合失败: {e}")
            return self._fit_weighted_least_squares_2d(centers_2d, weights)
            
    def _fit_weighted_least_squares_2d(self, centers_2d: np.ndarray, weights: np.ndarray) -> Dict[str, Any]:
        """使用加权最小二乘拟合2D直线"""
        # 计算加权中心
        total_weight = np.sum(weights)
        center = np.average(centers_2d, weights=weights, axis=0)
        
        # 计算协方差矩阵
        centered_points = centers_2d - center
        weighted_cov = np.zeros((2, 2))
        for i, point in enumerate(centered_points):
            weighted_cov += weights[i] * np.outer(point, point)
        weighted_cov /= total_weight
        
        # 特征值分解得到主方向
        eigenvals, eigenvecs = np.linalg.eigh(weighted_cov)
        main_direction = eigenvecs[:, np.argmax(eigenvals)]
        
        # 计算投影范围
        projections = np.dot(centered_points, main_direction)
        proj_min, proj_max = np.min(projections), np.max(projections)
        
        start_point = center + proj_min * main_direction
        end_point = center + proj_max * main_direction
        
        return {
            'type': 'weighted_line',
            'points': centers_2d,
            'center': center,
            'start': start_point,
            'end': end_point,
            'direction': main_direction,
            'eigenvalues': eigenvals,
            'length': proj_max - proj_min
        }
        
    def _fit_polynomial_2d(self, centers_2d: np.ndarray, weights: np.ndarray, degree: int = 2) -> Dict[str, Any]:
        """拟合多项式曲线"""
        try:
            # 选择主方向
            x_range = np.max(centers_2d[:, 0]) - np.min(centers_2d[:, 0])
            y_range = np.max(centers_2d[:, 1]) - np.min(centers_2d[:, 1])
            
            if x_range > y_range:
                X = centers_2d[:, 0]
                y = centers_2d[:, 1]
                is_x_major = True
            else:
                X = centers_2d[:, 1]
                y = centers_2d[:, 0]
                is_x_major = False
                
            # 多项式特征
            poly_features = PolynomialFeatures(degree=degree)
            X_poly = poly_features.fit_transform(X.reshape(-1, 1))
            
            # 加权最小二乘
            W = np.diag(weights)
            coeffs = np.linalg.solve(X_poly.T @ W @ X_poly, X_poly.T @ W @ y)
            
            # 生成曲线点
            t_vals = np.linspace(np.min(X), np.max(X), 100)
            curve_points = np.zeros((100, 2))
            
            if is_x_major:
                curve_points[:, 0] = t_vals
                curve_points[:, 1] = np.polyval(coeffs[::-1], t_vals)
            else:
                curve_points[:, 1] = t_vals
                curve_points[:, 0] = np.polyval(coeffs[::-1], t_vals)
                
            return {
                'type': 'polynomial',
                'points': centers_2d,
                'coefficients': coeffs,
                'degree': degree,
                'curve_points': curve_points,
                'is_x_major': is_x_major,
                'start': curve_points[0],
                'end': curve_points[-1],
                'length': np.sum([np.linalg.norm(curve_points[i+1] - curve_points[i]) 
                                for i in range(len(curve_points)-1)])
            }
            
        except Exception as e:
            print(f"    ⚠️ 多项式拟合失败: {e}")
            return self._fit_weighted_least_squares_2d(centers_2d, weights)
            
    def project_line_to_3d(self, line_2d: Dict[str, Any], point_cloud: o3d.geometry.PointCloud, 
                          depth_sample_points: int = 10) -> Dict[str, Any]:
        """
        将2D线性结构投影到3D点云
        
        Args:
            line_2d: 2D线性结构参数
            point_cloud: 3D点云
            depth_sample_points: 深度采样点数量
            
        Returns:
            line_3d: 3D线性结构参数
        """
        if line_2d['type'] == 'none' or len(line_2d['points']) == 0:
            return {'type': 'none', 'points': np.empty((0, 3))}
            
        # 获取点云数据
        points_3d = np.asarray(point_cloud.points)
        if len(points_3d) == 0:
            return {'type': 'none', 'points': np.empty((0, 3))}
            
        # 将3D点投影到2D图像平面
        points_2d_proj = self._project_3d_to_2d(points_3d)
        
        # 在2D线性结构上采样点
        if line_2d['type'] in ['line_segment', 'ransac_line', 'weighted_line']:
            # 直线情况
            start_2d = line_2d['start']
            end_2d = line_2d['end']
            
            # 在线段上均匀采样
            t_vals = np.linspace(0, 1, depth_sample_points)
            sample_points_2d = np.array([start_2d + t * (end_2d - start_2d) for t in t_vals])
            
        elif line_2d['type'] == 'polynomial':
            # 曲线情况
            curve_points = line_2d['curve_points']
            indices = np.linspace(0, len(curve_points)-1, depth_sample_points).astype(int)
            sample_points_2d = curve_points[indices]
        else:
            # 其他情况，使用原始点
            sample_points_2d = line_2d['points']
            
        # 为每个2D采样点找到对应的3D点
        sample_points_3d = []
        search_radius = 20.0  # 像素半径
        
        for point_2d in sample_points_2d:
            # 计算到该2D点的距离
            distances = np.linalg.norm(points_2d_proj - point_2d, axis=1)
            
            # 找到最近的几个点
            close_indices = np.where(distances < search_radius)[0]
            
            if len(close_indices) > 0:
                # 使用距离加权平均
                weights = 1.0 / (distances[close_indices] + 1e-6)
                weights /= np.sum(weights)
                weighted_point = np.average(points_3d[close_indices], weights=weights, axis=0)
                sample_points_3d.append(weighted_point)
            else:
                # 找最近的点
                nearest_idx = np.argmin(distances)
                sample_points_3d.append(points_3d[nearest_idx])
                
        sample_points_3d = np.array(sample_points_3d)
        
        # 在3D空间拟合线性结构
        if len(sample_points_3d) >= 2:
            return self._fit_3d_line(sample_points_3d, line_2d)
        else:
            return {'type': 'none', 'points': sample_points_3d}
            
    def _project_3d_to_2d(self, points_3d: np.ndarray) -> np.ndarray:
        """将3D点投影到2D图像平面"""
        # 应用相机外参（世界坐标系到相机坐标系）
        if points_3d.shape[1] == 3:
            points_3d_homo = np.hstack([points_3d, np.ones((len(points_3d), 1))])
        else:
            points_3d_homo = points_3d
            
        # 变换到相机坐标系
        cam_to_world = self.extrinsics
        world_to_cam = np.linalg.inv(cam_to_world)
        points_cam = (world_to_cam @ points_3d_homo.T).T[:, :3]
        
        # 投影到图像平面
        # 过滤掉相机后方的点
        valid_mask = points_cam[:, 2] > 0.01
        points_cam_valid = points_cam[valid_mask]
        
        if len(points_cam_valid) == 0:
            return np.empty((0, 2))
            
        points_2d = (self.K @ points_cam_valid.T).T
        points_2d = points_2d[:, :2] / points_2d[:, 2:3]  # 归一化
        
        # 构建完整的结果数组
        result = np.full((len(points_3d), 2), np.nan)
        result[valid_mask] = points_2d
        
        return result
        
    def _fit_3d_line(self, points_3d: np.ndarray, line_2d: Dict[str, Any]) -> Dict[str, Any]:
        """在3D空间拟合直线"""
        if len(points_3d) < 2:
            return {'type': 'none', 'points': points_3d}
            
        # 计算质心
        centroid = np.mean(points_3d, axis=0)
        
        # 计算协方差矩阵
        centered_points = points_3d - centroid
        cov_matrix = np.cov(centered_points.T)
        
        # 特征值分解得到主方向
        eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
        main_direction = eigenvecs[:, np.argmax(eigenvals)]
        
        # 计算投影范围
        projections = np.dot(centered_points, main_direction)
        proj_min, proj_max = np.min(projections), np.max(projections)
        
        start_point_3d = centroid + proj_min * main_direction
        end_point_3d = centroid + proj_max * main_direction
        
        return {
            'type': '3d_line',
            'points': points_3d,
            'centroid': centroid,
            'start': start_point_3d,
            'end': end_point_3d,
            'direction': main_direction,
            'eigenvalues': eigenvals,
            'length': proj_max - proj_min,
            'line_2d_ref': line_2d
        }
        
    def match_3d_lines(self, source_line: Dict[str, Any], target_line: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        """
        匹配两条3D直线并计算变换矩阵
        
        Args:
            source_line: 源点云的3D线性结构
            target_line: 目标点云的3D线性结构
            
        Returns:
            transform_matrix: 4x4变换矩阵
            confidence: 匹配置信度
        """
        if source_line['type'] == 'none' or target_line['type'] == 'none':
            print("    ⚠️ 线性结构为空，无法进行匹配")
            return np.eye(4), 0.0
            
        if len(source_line['points']) < 2 or len(target_line['points']) < 2:
            print("    ⚠️ 线性结构点数不足，无法进行匹配")
            return np.eye(4), 0.0
            
        # 提取线性结构的关键参数
        src_start = source_line['start']
        src_end = source_line['end']
        src_center = source_line['centroid']
        src_direction = source_line['direction']
        
        tgt_start = target_line['start']
        tgt_end = target_line['end']
        tgt_center = target_line['centroid']
        tgt_direction = target_line['direction']
        
        # 方法1: 基于线段端点的配准
        transform1, conf1 = self._match_by_endpoints(src_start, src_end, tgt_start, tgt_end)
        
        # 方法2: 基于质心和方向的配准  
        transform2, conf2 = self._match_by_center_direction(src_center, src_direction, 
                                                           tgt_center, tgt_direction)
        
        # 方法3: 基于点集的ICP配准
        transform3, conf3 = self._match_by_point_icp(source_line['points'], target_line['points'])
        
        # 选择最佳变换
        candidates = [(transform1, conf1, "endpoints"), 
                     (transform2, conf2, "center_direction"),
                     (transform3, conf3, "point_icp")]
        
        best_transform, best_conf, best_method = max(candidates, key=lambda x: x[1])
        
        print(f"    > 线性匹配最佳方法: {best_method}, 置信度: {best_conf:.4f}")
        
        return best_transform, best_conf
        
    def _match_by_endpoints(self, src_start: np.ndarray, src_end: np.ndarray,
                           tgt_start: np.ndarray, tgt_end: np.ndarray) -> Tuple[np.ndarray, float]:
        """基于线段端点进行匹配"""
        # 计算两种对应关系的变换
        # 对应关系1: src_start -> tgt_start, src_end -> tgt_end
        transform1 = self._compute_transform_from_points(
            np.array([src_start, src_end]),
            np.array([tgt_start, tgt_end])
        )
        
        # 对应关系2: src_start -> tgt_end, src_end -> tgt_start  
        transform2 = self._compute_transform_from_points(
            np.array([src_start, src_end]),
            np.array([tgt_end, tgt_start])
        )
        
        # 评估两种变换的质量
        conf1 = self._evaluate_transform_quality(
            np.array([src_start, src_end]),
            np.array([tgt_start, tgt_end]),
            transform1
        )
        
        conf2 = self._evaluate_transform_quality(
            np.array([src_start, src_end]),
            np.array([tgt_end, tgt_start]),
            transform2
        )
        
        if conf1 > conf2:
            return transform1, conf1
        else:
            return transform2, conf2
            
    def _match_by_center_direction(self, src_center: np.ndarray, src_direction: np.ndarray,
                                  tgt_center: np.ndarray, tgt_direction: np.ndarray) -> Tuple[np.ndarray, float]:
        """基于质心和方向进行匹配"""
        # 计算旋转矩阵（将src_direction旋转到tgt_direction）
        # 考虑方向可能需要翻转
        dot_product = np.dot(src_direction, tgt_direction)
        
        if abs(dot_product) < 0.1:  # 方向几乎垂直
            return np.eye(4), 0.0
            
        # 选择正向还是反向匹配
        if dot_product < 0:
            tgt_direction = -tgt_direction
            
        # 计算旋转矩阵
        if np.allclose(src_direction, tgt_direction):
            rotation_matrix = np.eye(3)
        elif np.allclose(src_direction, -tgt_direction):
            # 180度旋转，需要选择旋转轴
            rotation_axis = self._find_perpendicular_vector(src_direction)
            rotation_matrix = self._rotation_matrix_around_axis(rotation_axis, np.pi)
        else:
            # 一般情况的旋转
            rotation_axis = np.cross(src_direction, tgt_direction)
            rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
            angle = np.arccos(np.clip(np.dot(src_direction, tgt_direction), -1.0, 1.0))
            rotation_matrix = self._rotation_matrix_around_axis(rotation_axis, angle)
            
        # 计算平移向量
        rotated_src_center = rotation_matrix @ src_center
        translation = tgt_center - rotated_src_center
        
        # 构建变换矩阵
        transform = np.eye(4)
        transform[:3, :3] = rotation_matrix
        transform[:3, 3] = translation
        
        # 计算置信度（基于方向对齐程度）
        confidence = abs(dot_product)
        
        return transform, confidence
        
    def _match_by_point_icp(self, src_points: np.ndarray, tgt_points: np.ndarray) -> Tuple[np.ndarray, float]:
        """基于点集的ICP匹配"""
        if len(src_points) < 3 or len(tgt_points) < 3:
            return np.eye(4), 0.0
            
        try:
            # 创建Open3D点云
            src_pcd = o3d.geometry.PointCloud()
            src_pcd.points = o3d.utility.Vector3dVector(src_points)
            
            tgt_pcd = o3d.geometry.PointCloud()
            tgt_pcd.points = o3d.utility.Vector3dVector(tgt_points)
            
            # 计算特征描述子
            src_pcd.estimate_normals()
            tgt_pcd.estimate_normals()
            
            # ICP配准
            threshold = np.std(np.linalg.norm(src_points - np.mean(src_points, axis=0), axis=1)) * 2.0
            reg_result = o3d.pipelines.registration.registration_icp(
                src_pcd, tgt_pcd, threshold, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPoint()
            )
            
            return reg_result.transformation, reg_result.fitness
            
        except Exception as e:
            print(f"    ⚠️ ICP匹配失败: {e}")
            return np.eye(4), 0.0
            
    def _compute_transform_from_points(self, src_points: np.ndarray, tgt_points: np.ndarray) -> np.ndarray:
        """从对应点对计算变换矩阵"""
        if len(src_points) < 2:
            return np.eye(4)
            
        # 计算质心
        src_center = np.mean(src_points, axis=0)
        tgt_center = np.mean(tgt_points, axis=0)
        
        # 质心化
        src_centered = src_points - src_center
        tgt_centered = tgt_points - tgt_center
        
        # 计算旋转矩阵（使用Kabsch算法）
        if len(src_points) >= 3:
            # 3个以上点，可以计算完整的旋转
            H = src_centered.T @ tgt_centered
            U, S, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            
            # 确保是右手坐标系
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T
        else:
            # 少于3个点，只能计算部分旋转
            R = np.eye(3)
            
        # 计算平移
        t = tgt_center - R @ src_center
        
        # 构建4x4变换矩阵
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t
        
        return transform
        
    def _evaluate_transform_quality(self, src_points: np.ndarray, tgt_points: np.ndarray, 
                                  transform: np.ndarray) -> float:
        """评估变换质量"""
        if len(src_points) == 0:
            return 0.0
            
        # 变换源点
        if src_points.shape[1] == 3:
            src_homo = np.hstack([src_points, np.ones((len(src_points), 1))])
        else:
            src_homo = src_points
            
        transformed_points = (transform @ src_homo.T).T[:, :3]
        
        # 计算到目标点的距离
        distances = np.linalg.norm(transformed_points - tgt_points, axis=1)
        
        # 基于距离计算置信度（距离越小置信度越高）
        mean_distance = np.mean(distances)
        confidence = 1.0 / (1.0 + mean_distance)
        
        return confidence
        
    def _find_perpendicular_vector(self, v: np.ndarray) -> np.ndarray:
        """找到垂直于给定向量的单位向量"""
        v = v / np.linalg.norm(v)
        
        # 选择一个不平行的向量
        if abs(v[0]) < 0.9:
            temp = np.array([1, 0, 0])
        else:
            temp = np.array([0, 1, 0])
            
        # 计算叉积得到垂直向量
        perp = np.cross(v, temp)
        perp = perp / np.linalg.norm(perp)
        
        return perp
        
    def _rotation_matrix_around_axis(self, axis: np.ndarray, angle: float) -> np.ndarray:
        """绕任意轴旋转的旋转矩阵（Rodriguez公式）"""
        axis = axis / np.linalg.norm(axis)
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        
        # Rodriguez公式
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        
        R = np.eye(3) + sin_angle * K + (1 - cos_angle) * (K @ K)
        
        return R


def linear_registration_pipeline(yolo_model, source_image_path: str, target_image_path: str,
                               source_pcd: o3d.geometry.PointCloud, target_pcd: o3d.geometry.PointCloud,
                               camera_intrinsics: np.ndarray, camera_extrinsics: Optional[np.ndarray] = None,
                               fit_method: str = 'ransac', visualize: bool = False) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """
    基于限位器线性连接的完整配准流水线
    
    Args:
        yolo_model: YOLO模型实例
        source_image_path: 源图像路径
        target_image_path: 目标图像路径  
        source_pcd: 源点云
        target_pcd: 目标点云
        camera_intrinsics: 相机内参矩阵
        camera_extrinsics: 相机外参矩阵
        fit_method: 线性拟合方法 ['ransac', 'weighted_least_squares', 'polynomial']
        visualize: 是否可视化中间结果
        
    Returns:
        transform_matrix: 4x4变换矩阵
        confidence: 匹配置信度
        debug_info: 调试信息字典
    """
    print("\n--- 线性连接配准流水线 ---")
    
    # 初始化匹配器
    matcher = LinearLimiterMatcher(camera_intrinsics, camera_extrinsics)
    debug_info = {}
    
    try:
        # 步骤1: 检测源图像中的限位器
        print("    > 步骤1: 检测源图像限位器...")
        src_boxes, src_confidences = get_yolo_boxes_with_confidence(yolo_model, source_image_path)
        if len(src_boxes) < 2:
            print(f"    ⚠️ 源图像检测到的限位器数量不足 ({len(src_boxes)}<2)")
            return np.eye(4), 0.0, {'error': 'insufficient_source_limiters'}
            
        # 步骤2: 检测目标图像中的限位器
        print("    > 步骤2: 检测目标图像限位器...")
        tgt_boxes, tgt_confidences = get_yolo_boxes_with_confidence(yolo_model, target_image_path)
        if len(tgt_boxes) < 2:
            print(f"    ⚠️ 目标图像检测到的限位器数量不足 ({len(tgt_boxes)}<2)")
            return np.eye(4), 0.0, {'error': 'insufficient_target_limiters'}
        
        print(f"    > 检测结果: 源{len(src_boxes)}个, 目标{len(tgt_boxes)}个限位器")
        debug_info['src_detections'] = len(src_boxes)
        debug_info['tgt_detections'] = len(tgt_boxes)
        
        # 步骤3: 提取限位器中心点
        src_centers_2d, src_weights = matcher.extract_limiter_centers_2d(src_boxes, src_confidences)
        tgt_centers_2d, tgt_weights = matcher.extract_limiter_centers_2d(tgt_boxes, tgt_confidences)
        
        # 步骤4: 拟合2D线性结构
        print(f"    > 步骤3: 拟合2D线性结构 (方法: {fit_method})...")
        src_line_2d = matcher.fit_linear_structure_2d(src_centers_2d, src_weights, fit_method)
        tgt_line_2d = matcher.fit_linear_structure_2d(tgt_centers_2d, tgt_weights, fit_method)
        
        if src_line_2d['type'] == 'none' or tgt_line_2d['type'] == 'none':
            print("    ⚠️ 2D线性结构拟合失败")
            return np.eye(4), 0.0, {'error': '2d_line_fitting_failed'}
            
        print(f"    > 源线性结构: {src_line_2d['type']}, 长度: {src_line_2d.get('length', 0):.2f}")
        print(f"    > 目标线性结构: {tgt_line_2d['type']}, 长度: {tgt_line_2d.get('length', 0):.2f}")
        
        debug_info['src_line_2d'] = src_line_2d
        debug_info['tgt_line_2d'] = tgt_line_2d
        
        # 步骤5: 投影到3D点云
        print("    > 步骤4: 投影2D线性结构到3D点云...")
        src_line_3d = matcher.project_line_to_3d(src_line_2d, source_pcd)
        tgt_line_3d = matcher.project_line_to_3d(tgt_line_2d, target_pcd)
        
        if src_line_3d['type'] == 'none' or tgt_line_3d['type'] == 'none':
            print("    ⚠️ 3D投影失败")
            return np.eye(4), 0.0, {'error': '3d_projection_failed'}
            
        print(f"    > 3D线性结构投影完成: 源{len(src_line_3d['points'])}点, 目标{len(tgt_line_3d['points'])}点")
        debug_info['src_line_3d'] = src_line_3d
        debug_info['tgt_line_3d'] = tgt_line_3d
        
        # 步骤6: 3D线性匹配
        print("    > 步骤5: 3D线性结构匹配...")
        transform_matrix, confidence = matcher.match_3d_lines(src_line_3d, tgt_line_3d)
        
        print(f"    > 线性匹配完成: 置信度 {confidence:.4f}")
        debug_info['linear_confidence'] = confidence
        
        # 可视化（如果启用）
        if visualize:
            _visualize_linear_registration(source_pcd, target_pcd, src_line_3d, tgt_line_3d, 
                                         transform_matrix, "线性连接配准结果")
        
        return transform_matrix, confidence, debug_info
        
    except Exception as e:
        print(f"    ❌ 线性配准流水线失败: {e}")
        return np.eye(4), 0.0, {'error': str(e)}


def _visualize_linear_registration(source_pcd: o3d.geometry.PointCloud, target_pcd: o3d.geometry.PointCloud,
                                 src_line_3d: Dict[str, Any], tgt_line_3d: Dict[str, Any],
                                 transform: np.ndarray, title: str = "线性配准可视化"):
    """可视化线性配准结果"""
    try:
        # 创建线段几何体
        geometries = []
        
        # 源点云（橙色）
        src_vis = o3d.geometry.PointCloud(source_pcd)
        src_vis.paint_uniform_color([1.0, 0.7, 0.0])
        geometries.append(src_vis)
        
        # 目标点云（蓝色）
        tgt_vis = o3d.geometry.PointCloud(target_pcd)
        tgt_vis.paint_uniform_color([0.0, 0.6, 0.9])
        geometries.append(tgt_vis)
        
        # 源线性结构（红色）
        if src_line_3d['type'] != 'none' and len(src_line_3d['points']) >= 2:
            src_line_points = [src_line_3d['start'], src_line_3d['end']]
            src_line_lines = [[0, 1]]
            src_line_geo = o3d.geometry.LineSet()
            src_line_geo.points = o3d.utility.Vector3dVector(src_line_points)
            src_line_geo.lines = o3d.utility.Vector2iVector(src_line_lines)
            src_line_geo.paint_uniform_color([1.0, 0.0, 0.0])
            geometries.append(src_line_geo)
        
        # 目标线性结构（绿色）
        if tgt_line_3d['type'] != 'none' and len(tgt_line_3d['points']) >= 2:
            tgt_line_points = [tgt_line_3d['start'], tgt_line_3d['end']]
            tgt_line_lines = [[0, 1]]
            tgt_line_geo = o3d.geometry.LineSet()
            tgt_line_geo.points = o3d.utility.Vector3dVector(tgt_line_points)
            tgt_line_geo.lines = o3d.utility.Vector2iVector(tgt_line_lines)
            tgt_line_geo.paint_uniform_color([0.0, 1.0, 0.0])
            geometries.append(tgt_line_geo)
        
        # 变换后的源点云（紫色）
        src_transformed = o3d.geometry.PointCloud(source_pcd)
        src_transformed.transform(transform)
        src_transformed.paint_uniform_color([0.8, 0.0, 0.8])
        geometries.append(src_transformed)
        
        # 显示
        display_pcds(geometries, window_title=title)
        
    except Exception as e:
        print(f"    ⚠️ 线性配准可视化失败: {e}")


def create_enhanced_registration_function():
    """
    创建增强的配准函数，结合线性连接和传统方法
    """
    def enhanced_registration(source_pcd: o3d.geometry.PointCloud, target_pcd: o3d.geometry.PointCloud,
                            voxel_size: float, yolo_model=None, source_image_path: Optional[str] = None, 
                            target_image_path: Optional[str] = None, camera_intrinsics: Optional[np.ndarray] = None,
                            camera_extrinsics: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """
        增强的配准函数：首先尝试线性连接配准，失败时回退到传统方法
        
        Args:
            source_pcd: 源点云
            target_pcd: 目标点云
            voxel_size: 体素大小
            yolo_model: YOLO模型（可选，用于线性连接配准）
            source_image_path: 源图像路径（可选）
            target_image_path: 目标图像路径（可选）
            camera_intrinsics: 相机内参（可选）
            camera_extrinsics: 相机外参（可选）
            
        Returns:
            transform_matrix: 4x4变换矩阵
            total_time: 总耗时
        """
        total_start = time.time()
        
        # 尝试线性连接配准
        if (yolo_model is not None and source_image_path is not None 
            and target_image_path is not None and camera_intrinsics is not None):
            
            print("    > 尝试线性连接配准...")
            linear_transform, linear_conf, debug_info = linear_registration_pipeline(
                yolo_model, source_image_path, target_image_path,
                source_pcd, target_pcd, camera_intrinsics, camera_extrinsics,
                fit_method='ransac', visualize=getattr(config, 'VISUALIZATION_ENABLED', False)
            )
            
            # 如果线性配准成功且置信度较高
            if linear_conf > 0.3:
                print(f"    ✅ 线性连接配准成功，置信度: {linear_conf:.4f}")
                total_time = time.time() - total_start
                return linear_transform, total_time
            else:
                print(f"    ⚠️ 线性连接配准置信度较低 ({linear_conf:.4f})，回退到传统方法")
        
        # 回退到传统RANSAC+ICP方法
        print("    > 使用传统RANSAC+ICP配准...")
        # 导入传统配准方法
        try:
            from ..core.registration import registration
        except Exception:
            from registration import registration  # type: ignore
            
        transform_matrix, reg_time = registration(source_pcd, target_pcd, voxel_size)
        total_time = time.time() - total_start
        
        return transform_matrix, total_time
    
    return enhanced_registration
