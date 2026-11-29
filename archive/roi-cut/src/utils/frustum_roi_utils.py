# src/utils/frustum_roi_utils.py
"""
C1 创新点实现：跨模态候选生成（2D→3D）
- 2D检测框反投影为3D视锥
- 精确的视锥-点云相交计算
- 多候选ROI生成与评分
"""
from __future__ import annotations
import copy
import numpy as np
import open3d as o3d
from typing import List, Tuple, Dict, Optional
try:
    import cv2
except ImportError:
    cv2 = None


class FrustumROIGenerator:
    """基于2D检测框生成3D视锥ROI的核心类"""
    
    def __init__(self, intrinsics: o3d.camera.PinholeCameraIntrinsic, 
                 camera_extrinsics: Optional[np.ndarray] = None):
        """
        Args:
            intrinsics: 相机内参
            camera_extrinsics: 相机外参矩阵 (4x4) LiDAR->Camera变换
        """
        self.intrinsics = intrinsics
        self.camera_extrinsics = camera_extrinsics if camera_extrinsics is not None else np.eye(4)
        self.lidar_to_camera = self.camera_extrinsics
        self.camera_to_lidar = np.linalg.inv(self.camera_extrinsics)

    def get_bbox_specific_depth_range(self, pcd: o3d.geometry.PointCloud, 
                                    bbox: Tuple[int, int, int, int]) -> Optional[Tuple[float, float]]:
        """
        基于2D检测框获取对应区域的精确深度范围
        
        Args:
            pcd: 输入点云（相机坐标系）
            bbox: (x1, y1, x2, y2) 2D检测框
            
        Returns:
            depth_range: (depth_min, depth_max) 或 None（如果区域无有效点）
        """
        # 导入投影函数
        from .geometry_utils import project_points_to_image
        
        points_camera = np.asarray(pcd.points)
        
        # 将点云投影到2D图像平面
        pixels, depths, valid_idx = project_points_to_image(points_camera, self.intrinsics)
        
        if len(pixels) == 0:
            return None
        
        # 找到落在2D检测框内的点
        x1, y1, x2, y2 = bbox
        in_bbox_mask = (pixels[:, 0] >= x1) & (pixels[:, 0] <= x2) & \
                       (pixels[:, 1] >= y1) & (pixels[:, 1] <= y2)
        
        if not np.any(in_bbox_mask):
            print(f"    [调试] 检测框 {bbox} 内无投影点")
            return None
        
        # 获取检测框区域内点的深度分布
        bbox_depths = depths[in_bbox_mask]
        
        # 使用5%-95%分位数作为深度范围，避免异常值
        depth_min = float(np.percentile(bbox_depths, 5))
        depth_max = float(np.percentile(bbox_depths, 95))
        
        # 适当扩展范围以确保包含完整目标
        depth_range_size = depth_max - depth_min
        margin = max(0.2, depth_range_size * 0.1)  # 至少20cm的边际
        
        depth_min = max(0.1, depth_min - margin)
        depth_max = min(50.0, depth_max + margin)
        
        print(f"    [调试] 检测框特定深度范围: ({depth_min:.2f}, {depth_max:.2f})m, 基于{len(bbox_depths)}个点")
        
        return (depth_min, depth_max)
    
        
    def generate_frustum_from_bbox(self, bbox: Tuple[int, int, int, int], 
                                   depth_range: Tuple[float, float] = (0.5, 10.0)) -> np.ndarray:
        """
        从2D边界框生成3D视锥的8个顶点坐标（相机坐标系）
        
        Args:
            bbox: (x1, y1, x2, y2) 2D边界框
            depth_range: (near, far) 深度范围
            
        Returns:
            frustum_points: (8, 3) 视锥的8个顶点（相机坐标系）
        """
        x1, y1, x2, y2 = bbox
        near, far = depth_range
        
        # 相机内参
        K = self.intrinsics.intrinsic_matrix
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        # 将2D框的4个角点反投影到近平面和远平面
        corners_2d = np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ])
        
        # 生成视锥的8个顶点（4个近平面 + 4个远平面）
        frustum_points = np.zeros((8, 3))
        
        for i, (u, v) in enumerate(corners_2d):
            # 近平面点
            x_near = (u - cx) * near / fx
            y_near = (v - cy) * near / fy
            frustum_points[i] = [x_near, y_near, near]
            
            # 远平面点
            x_far = (u - cx) * far / fx
            y_far = (v - cy) * far / fy
            frustum_points[i + 4] = [x_far, y_far, far]
            
        return frustum_points
    
    def create_frustum_mesh(self, frustum_points: np.ndarray) -> o3d.geometry.TriangleMesh:
        """
        从视锥顶点创建三角网格用于可视化
        
        Args:
            frustum_points: (8, 3) 视锥顶点
            
        Returns:
            frustum_mesh: 视锥的三角网格
        """
        # 定义视锥的12个三角面（每个面2个三角形）
        triangles = [
            # 近平面 (0,1,2,3)
            [0, 1, 2], [0, 2, 3],
            # 远平面 (4,5,6,7)
            [4, 5, 6], [4, 6, 7],
            # 侧面
            [0, 1, 5], [0, 5, 4],  # 顶面
            [1, 2, 6], [1, 6, 5],  # 右面
            [2, 3, 7], [2, 7, 6],  # 底面
            [3, 0, 4], [3, 4, 7],  # 左面
        ]
        
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(frustum_points)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.paint_uniform_color([1.0, 0.0, 0.0])  # 红色
        mesh.compute_vertex_normals()
        
        return mesh
    
    def point_in_frustum_vectorized(self, points: np.ndarray, 
                                   frustum_points: np.ndarray) -> np.ndarray:
        """
        向量化判断点是否在视锥内
        
        Args:
            points: (N, 3) 点云坐标（相机坐标系）
            frustum_points: (8, 3) 视锥顶点
            
        Returns:
            mask: (N,) 布尔数组，True表示点在视锥内
        """
        # 简化版本：使用包围盒近似
        min_bounds = np.min(frustum_points, axis=0)
        max_bounds = np.max(frustum_points, axis=0)
        
        mask = np.all((points >= min_bounds) & (points <= max_bounds), axis=1)
        
        # 进一步精确判断：检查点是否在视锥的投影范围内
        if np.any(mask):
            candidate_points = points[mask]
            
            # 投影到图像平面检查
            z = candidate_points[:, 2]
            valid_z = z > 1e-6
            if np.any(valid_z):
                K = self.intrinsics.intrinsic_matrix
                fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
                
                u = candidate_points[:, 0] * fx / z + cx
                v = candidate_points[:, 1] * fy / z + cy
                
                # 获取原始bbox范围
                near_points = frustum_points[:4]  # 近平面4个点
                u_proj = near_points[:, 0] * fx / near_points[:, 2] + cx
                v_proj = near_points[:, 1] * fy / near_points[:, 2] + cy
                
                x1, x2 = np.min(u_proj), np.max(u_proj)
                y1, y2 = np.min(v_proj), np.max(v_proj)
                
                # 检查投影点是否在2D框内
                in_bbox = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2) & valid_z
                
                # 更新mask
                temp_mask = np.zeros(len(candidate_points), dtype=bool)
                if np.any(valid_z):
                    temp_mask[valid_z] = in_bbox
                
                original_indices = np.where(mask)[0]
                mask[original_indices] = temp_mask
        
        return mask
    
    def extract_roi_from_frustum(self, pcd: o3d.geometry.PointCloud, 
                                bbox: Tuple[int, int, int, int],
                                depth_range: Optional[Tuple[float, float]] = None,
                                adaptive_depth: bool = True) -> o3d.geometry.PointCloud:
        """
        基于2D检测框提取3D ROI点云
        
        Args:
            pcd: 输入点云（原始坐标系，可能是LiDAR坐标系）
            bbox: (x1, y1, x2, y2) 2D检测框
            depth_range: 固定深度范围，如果为None则自适应
            adaptive_depth: 是否使用自适应深度范围
            
        Returns:
            roi_pcd: ROI区域的点云（保持原始坐标系）
        """
        print(f"    [调试] 处理bbox: {bbox}")
        
        # 点云已经在相机坐标系中（从深度图生成），无需坐标变换
        points_camera = np.asarray(pcd.points)
        print(f"    [调试] 点云状态: {len(points_camera)} 点, Z范围: [{np.min(points_camera[:, 2]):.2f}, {np.max(points_camera[:, 2]):.2f}]")
        
        # 检查相机前方的点数
        positive_z_mask = points_camera[:, 2] > 0
        positive_z_count = np.sum(positive_z_mask)
        print(f"    [调试] 相机前方点数: {positive_z_count}/{len(points_camera)} ({100.0*positive_z_count/len(points_camera):.1f}%)")
        
        if adaptive_depth and depth_range is None:
            # 新方法：基于检测框区域确定精确深度范围
            depth_range = self.get_bbox_specific_depth_range(pcd, bbox)
            
            # 如果检测框特定方法失败，回退到改进的全局方法
            if depth_range is None:
                print("    [调试] 回退到全局深度范围计算")
                if positive_z_count > 0:
                    z_positive = points_camera[points_camera[:, 2] > 0, 2]
                    # 使用更保守的分位数，避免过度扩展
                    depth_min = float(max(0.1, np.percentile(z_positive, 10)))  # 10%分位数
                    depth_max = float(min(50.0, np.percentile(z_positive, 90)))  # 90%分位数
                    depth_range = (depth_min, depth_max)
                    print(f"    [调试] 全局深度范围: ({depth_min:.2f}, {depth_max:.2f})m")
                else:
                    depth_range = (0.1, 50.0)  # 默认范围
                    print("    [调试] 无相机前方点，使用默认深度范围")
        
        if depth_range is None:
            depth_range = (0.1, 50.0)  # 更大的默认范围
        
        # 生成精确的视锥
        frustum_points = self.generate_frustum_from_bbox(bbox, depth_range)
        
        # 提取视锥内的点
        mask = self.point_in_frustum_vectorized(points_camera, frustum_points)
        
        if not np.any(mask):
            print(f"    ⚠️ 视锥内无有效点，bbox: {bbox}, depth_range: {depth_range}")
            print(f"    [调试] 视锥边界: min={np.min(frustum_points, axis=0)}, max={np.max(frustum_points, axis=0)}")
            return o3d.geometry.PointCloud()
        
        # 返回原坐标系的ROI点云
        roi_indices = np.where(mask)[0]
        roi_pcd = pcd.select_by_index(roi_indices)
        
        print(f"    > 视锥ROI提取: {len(roi_indices)}/{len(pcd.points)} 点, "
              f"depth_range: ({depth_range[0]:.2f}, {depth_range[1]:.2f})m")
        
        return roi_pcd
    
    def generate_multiple_roi_candidates(self, pcd: o3d.geometry.PointCloud,
                                       yolo_boxes: np.ndarray,
                                       confidence_scores: Optional[np.ndarray] = None) -> List[Dict]:
        """
        基于多个YOLO检测框生成多个ROI候选
        
        Args:
            pcd: 输入点云
            yolo_boxes: (N, 4) YOLO检测框数组
            confidence_scores: (N,) 检测置信度分数
            
        Returns:
            candidates: 候选ROI列表，每个包含{roi_pcd, bbox, score, frustum_mesh}
        """
        candidates = []
        
        if yolo_boxes is None or len(yolo_boxes) == 0:
            return candidates
        
        if confidence_scores is None:
            confidence_scores = np.ones(len(yolo_boxes))
        
        for i, (bbox, conf_score) in enumerate(zip(yolo_boxes, confidence_scores)):
            x1, y1, x2, y2 = map(int, bbox)
            
            # 提取该检测框对应的ROI
            roi_pcd = self.extract_roi_from_frustum(pcd, (x1, y1, x2, y2))
            
            if len(roi_pcd.points) < 50:  # 过滤点数过少的ROI
                continue
            
            # 为可视化创建视锥网格
            frustum_points_cam = self.generate_frustum_from_bbox((x1, y1, x2, y2))
            # 转换回LiDAR坐标系用于可视化
            frustum_points_lidar = (self.camera_to_lidar @ 
                                  np.hstack([frustum_points_cam, 
                                           np.ones((8, 1))]).T).T[:, :3]
            frustum_mesh = self.create_frustum_mesh(frustum_points_lidar)
            
            # 计算ROI质量分数（结合检测置信度和点云密度）
            roi_score = conf_score * min(1.0, len(roi_pcd.points) / 1000.0)
            
            candidates.append({
                'roi_pcd': roi_pcd,
                'bbox': (x1, y1, x2, y2),
                'confidence': conf_score,
                'roi_score': roi_score,
                'point_count': len(roi_pcd.points),
                'frustum_mesh': frustum_mesh,
                'frustum_id': i
            })
        
        # 按ROI质量分数排序
        candidates.sort(key=lambda x: x['roi_score'], reverse=True)
        
        print(f"    > 生成 {len(candidates)} 个有效ROI候选")
        return candidates


def enhanced_crop_pcd_by_yolo_boxes(pcd: o3d.geometry.PointCloud,
                                   yolo_boxes: np.ndarray,
                                   intrinsics: o3d.camera.PinholeCameraIntrinsic,
                                   camera_extrinsics: Optional[np.ndarray] = None,
                                   method: str = 'frustum') -> o3d.geometry.PointCloud:
    """
    增强版的点云裁剪函数，支持视锥方法和原始方法
    
    Args:
        pcd: 输入点云
        yolo_boxes: YOLO检测框
        intrinsics: 相机内参
        camera_extrinsics: 相机外参
        method: 'frustum' 或 'legacy'
        
    Returns:
        裁剪后的点云
    """
    if method == 'legacy':
        # 使用原有的crop_pcd_by_yolo_boxes方法
        from .geometry_utils import crop_pcd_by_yolo_boxes
        return crop_pcd_by_yolo_boxes(pcd, yolo_boxes, intrinsics)
    
    elif method == 'frustum':
        # 使用新的视锥方法
        roi_generator = FrustumROIGenerator(intrinsics, camera_extrinsics)
        candidates = roi_generator.generate_multiple_roi_candidates(pcd, yolo_boxes)
        
        if not candidates:
            print("    ⚠️ 未生成有效的视锥ROI候选")
            return o3d.geometry.PointCloud()
        
        # 合并所有候选ROI（或选择最佳的）
        if len(candidates) == 1:
            return candidates[0]['roi_pcd']
        else:
            # 合并多个ROI
            all_points = []
            all_colors = []
            for candidate in candidates:
                roi_points = np.asarray(candidate['roi_pcd'].points)
                if roi_points.size > 0:
                    all_points.append(roi_points)
                    if candidate['roi_pcd'].has_colors():
                        all_colors.append(np.asarray(candidate['roi_pcd'].colors))
            
            if not all_points:
                return o3d.geometry.PointCloud()
            
            combined_pcd = o3d.geometry.PointCloud()
            combined_pcd.points = o3d.utility.Vector3dVector(np.vstack(all_points))
            if all_colors:
                combined_pcd.colors = o3d.utility.Vector3dVector(np.vstack(all_colors))
            
            # 去除重复点
            combined_pcd = combined_pcd.remove_duplicated_points()
            
            print(f"    > 合并 {len(candidates)} 个ROI候选，最终点数: {len(combined_pcd.points)}")
            return combined_pcd
    
    else:
        raise ValueError(f"Unsupported method: {method}")


# 注意：get_target_pcd_in_roi函数已在geometry_utils.py中实现
