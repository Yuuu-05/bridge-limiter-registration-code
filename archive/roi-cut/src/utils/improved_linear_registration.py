"""
改进的线性连接配准模块
修复原有问题，增加调试功能和可视化
"""
import numpy as np
import open3d as o3d
from typing import List, Tuple, Optional, Dict, Any
import time
import matplotlib.pyplot as plt
import os
from pathlib import Path

# 相对/绝对导入兼容
try:
    from .. import config
    from .yolo_utils import get_yolo_boxes_with_confidence
    from .visualization_utils import display_pcds
    from .geometry_utils import project_points_to_image
except Exception:
    try:
        import config  # type: ignore
        from yolo_utils import get_yolo_boxes_with_confidence  # type: ignore
        from visualization_utils import display_pcds  # type: ignore
        from geometry_utils import project_points_to_image  # type: ignore
    except Exception:
        def display_pcds(*args, **kwargs):
            pass
        def project_points_to_image(*args, **kwargs):
            return np.empty((0, 2)), np.empty((0,)), np.empty((0,), dtype=bool)
        def get_yolo_boxes_with_confidence(*args, **kwargs):
            return np.empty((0, 4)), np.empty((0,))

class ImprovedLinearMatcher:
    """改进的线性限位器匹配器"""
    
    def __init__(self, camera_intrinsics: np.ndarray, camera_extrinsics: Optional[np.ndarray] = None,
                 debug_dir: str = "debug_linear"):
        """
        初始化改进的线性匹配器
        
        Args:
            camera_intrinsics: 相机内参矩阵 (3x3)
            camera_extrinsics: 相机外参矩阵 (4x4)
            debug_dir: 调试信息保存目录
        """
        self.K = camera_intrinsics
        self.extrinsics = camera_extrinsics if camera_extrinsics is not None else np.eye(4)
        
        # 创建调试目录
        self.debug_dir = Path(debug_dir)
        self.debug_dir.mkdir(exist_ok=True)
        
        print(f"    [调试] 线性匹配器初始化完成，调试目录: {self.debug_dir}")
        
    def extract_ring_structure_2d(self, yolo_boxes: np.ndarray, confidences: np.ndarray,
                                   image_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        从YOLO检测框中提取环形连接结构（相邻框连成环）

        Args:
            yolo_boxes: YOLO检测框 (N, 4) [x1, y1, x2, y2]
            confidences: 置信度分数 (N,)
            image_path: 图像路径，用于调试可视化

        Returns:
            ring_points_2d: 环形结构的关键点坐标 (M, 2)
            weights: 对应的权重 (M,)
        """
        if len(yolo_boxes) == 0:
            print("    [调试] 无YOLO检测框")
            return np.empty((0, 2)), np.empty((0,))

        # 计算检测框中心点
        centers_2d = np.zeros((len(yolo_boxes), 2))
        centers_2d[:, 0] = (yolo_boxes[:, 0] + yolo_boxes[:, 2]) / 2  # u
        centers_2d[:, 1] = (yolo_boxes[:, 1] + yolo_boxes[:, 3]) / 2  # v

        print(f"    [调试] 检测到 {len(centers_2d)} 个限位器中心点")
        print(f"    [调试] 中心点坐标范围: u=[{np.min(centers_2d[:, 0]):.1f}, {np.max(centers_2d[:, 0]):.1f}], v=[{np.min(centers_2d[:, 1]):.1f}, {np.max(centers_2d[:, 1]):.1f}]")

        # 🔧 关键修复：构建环形连接结构
        ring_points, ring_weights = self._build_ring_connection(centers_2d, confidences)

        # 保存环形结构调试图像
        if image_path and os.path.exists(image_path):
            self._save_ring_debug_image(image_path, centers_2d, ring_points, confidences, "ring_structure")

        return ring_points, ring_weights

    def _build_ring_connection(self, centers_2d: np.ndarray, confidences: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        构建检测框的环形连接结构 - 改进版

        策略：
        1. 按照空间相邻关系连接检测框
        2. 形成闭合的梯形/多边形环
        3. 确保相邻框真正相邻连接
        """
        if len(centers_2d) < 3:
            print("    [调试] 点数不足以形成环形结构，使用原始点")
            return centers_2d, confidences

        print(f"    [调试] 开始构建{len(centers_2d)}个检测框的环形连接")

        # 方法1：尝试使用凸包形成外围环
        try:
            from scipy.spatial import ConvexHull

            # 如果点数适中(3-8个)，使用凸包方法
            if len(centers_2d) <= 8:
                hull = ConvexHull(centers_2d)
                hull_indices = hull.vertices

                # 按照凸包顺序排序（已经是逆时针）
                ring_points = centers_2d[hull_indices]
                ring_weights = confidences[hull_indices]

                print(f"    [调试] 凸包环形结构: {len(ring_points)} 个点")

                # 如果凸包包含了大部分点，直接使用
                if len(ring_points) >= len(centers_2d) * 0.7:
                    return ring_points, ring_weights
                else:
                    # 否则，尝试加入内部高置信度点
                    return self._add_interior_points_to_ring(centers_2d, confidences, hull_indices, ring_points, ring_weights)
            else:
                # 点数过多，使用简化方法
                return self._build_ring_simple(centers_2d, confidences)

        except ImportError:
            print("    [调试] scipy不可用，使用简化的环形构建方法")
            return self._build_ring_simple(centers_2d, confidences)
        except Exception as e:
            print(f"    [调试] 凸包计算失败: {e}，使用简化方法")
            return self._build_ring_simple(centers_2d, confidences)

    def _add_interior_points_to_ring(self, centers_2d: np.ndarray, confidences: np.ndarray,
                                    hull_indices: np.ndarray, hull_points: np.ndarray,
                                    hull_weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """将内部高置信度点添加到环形结构中"""
        remaining_indices = set(range(len(centers_2d))) - set(hull_indices)

        if not remaining_indices:
            return hull_points, hull_weights

        # 按置信度选择内部点
        remaining_confidences = confidences[list(remaining_indices)]
        threshold = np.percentile(remaining_confidences, 50)  # 选择前50%
        high_conf_indices = [i for i in remaining_indices if confidences[i] >= threshold]

        if not high_conf_indices:
            return hull_points, hull_weights

        interior_points = centers_2d[high_conf_indices]
        interior_weights = confidences[high_conf_indices]

        # 将内部点插入到环中 - 按角度插入到合适位置
        ring_center = np.mean(hull_points, axis=0)

        # 计算凸包点的角度
        hull_angles = np.arctan2(hull_points[:, 1] - ring_center[1], hull_points[:, 0] - ring_center[0])

        # 计算内部点的角度
        interior_angles = np.arctan2(interior_points[:, 1] - ring_center[1], interior_points[:, 0] - ring_center[0])

        # 合并所有点和角度，按角度排序
        all_points = np.vstack([hull_points, interior_points])
        all_weights = np.hstack([hull_weights, interior_weights])
        all_angles = np.hstack([hull_angles, interior_angles])

        # 按角度排序
        sorted_indices = np.argsort(all_angles)
        ring_points = all_points[sorted_indices]
        ring_weights = all_weights[sorted_indices]

        print(f"    [调试] 添加{len(interior_points)}个内部点，最终环形结构: {len(ring_points)}个点")

        return ring_points, ring_weights

    def _build_ring_simple(self, centers_2d: np.ndarray, confidences: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """简化的环形构建方法（当scipy不可用时）"""
        # 计算中心点
        center = np.mean(centers_2d, axis=0)

        # 按极角排序（形成环形）
        angles = np.arctan2(centers_2d[:, 1] - center[1], centers_2d[:, 0] - center[0])
        sorted_indices = np.argsort(angles)

        ring_points = centers_2d[sorted_indices]
        ring_weights = confidences[sorted_indices]

        print(f"    [调试] 简化环形结构: {len(ring_points)} 个点按极角排序")

        return ring_points, ring_weights

    def _save_ring_debug_image(self, image_path: str, centers_2d: np.ndarray,
                              ring_points: np.ndarray, confidences: np.ndarray, prefix: str):
        """保存环形结构调试图像"""
        try:
            import cv2
            image = cv2.imread(image_path)
            if image is None:
                print(f"    [调试] 无法读取图像: {image_path}")
                return

            # 绘制所有检测框中心点（小灰点）
            for i, center in enumerate(centers_2d):
                cx, cy = map(int, center)
                cv2.circle(image, (cx, cy), 4, (128, 128, 128), -1)  # 灰色小点
                cv2.putText(image, f'{i}', (cx+8, cy-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)

            # 绘制环形结构的关键点（大红点）
            for i, point in enumerate(ring_points):
                cx, cy = map(int, point)
                cv2.circle(image, (cx, cy), 8, (0, 0, 255), -1)  # 红色大点
                cv2.putText(image, f'R{i}', (cx+10, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # 绘制环形连接线（形成梯形/多边形环）
            if len(ring_points) >= 3:
                # 确保坐标在图像范围内
                h, w = image.shape[:2]
                ring_points_clipped = np.array([
                    [max(0, min(w-1, int(pt[0]))), max(0, min(h-1, int(pt[1])))]
                    for pt in ring_points
                ])

                # 连接相邻点形成闭合环形
                for i in range(len(ring_points_clipped)):
                    start_pt = tuple(ring_points_clipped[i])
                    end_pt = tuple(ring_points_clipped[(i + 1) % len(ring_points_clipped)])  # 环形连接

                    # 绘制连接线（绿色粗线）
                    cv2.line(image, start_pt, end_pt, (0, 255, 0), 3)  # 绿色连接线

                    # 在连接线中点标注连接序号
                    mid_pt = ((start_pt[0] + end_pt[0]) // 2, (start_pt[1] + end_pt[1]) // 2)
                    cv2.putText(image, f'{i+1}', mid_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # 绘制环形中心点（黄色十字）
                ring_center = np.mean(ring_points, axis=0).astype(int)
                ring_center = (max(0, min(w-1, ring_center[0])), max(0, min(h-1, ring_center[1])))
                cv2.drawMarker(image, ring_center, (0, 255, 255), cv2.MARKER_CROSS, 15, 3)

                # 标注环形信息
                cv2.putText(image, f'Ring: {len(ring_points)} points',
                           (ring_center[0]-60, ring_center[1]-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # 计算环形面积和周长（用于调试）
                if len(ring_points_clipped) >= 3:
                    # 计算简单多边形面积
                    area = cv2.contourArea(ring_points_clipped.astype(np.int32))
                    perimeter = cv2.arcLength(ring_points_clipped.astype(np.int32), True)
                    cv2.putText(image, f'Area: {area:.0f}px²',
                               (ring_center[0]-60, ring_center[1]+20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # 保存图像
            output_path = self.debug_dir / f"{prefix}_{Path(image_path).stem}.png"
            success = cv2.imwrite(str(output_path), image)
            if success:
                print(f"    [调试] 已保存环形结构图像: {output_path}")
            else:
                print(f"    [调试] 保存环形结构图像失败: {output_path}")

        except Exception as e:
            print(f"    [调试] 保存环形结构图像失败: {e}")
            import traceback
            traceback.print_exc()

    def project_ring_to_3d(self, ring_points_2d: np.ndarray, point_cloud: 'o3d.geometry.PointCloud') -> Dict[str, Any]:
        """
        将2D环形结构投影到3D点云

        Args:
            ring_points_2d: 环形结构的2D关键点 (N, 2)
            point_cloud: 3D点云

        Returns:
            ring_3d: 3D环形结构参数
        """
        if len(ring_points_2d) < 3:
            return {'type': 'none', 'points': np.empty((0, 3))}

        points_3d = np.asarray(point_cloud.points)
        if len(points_3d) == 0:
            return {'type': 'none', 'points': np.empty((0, 3))}

        print(f"    [调试] 开始2D环形结构到3D投影，点云有{len(points_3d)}个点")

        # 将3D点投影到2D
        if hasattr(self.K, 'intrinsic_matrix'):
            # 如果是Open3D的PinholeCameraIntrinsic对象
            pixels, depths, valid_indices = project_points_to_image(points_3d, self.K)
        else:
            # 如果是numpy矩阵，需要转换为Open3D对象
            import open3d as o3d
            # 从矩阵中提取参数，创建Open3D内参对象
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]
            # 使用默认图像尺寸，因为project_points_to_image只需要内参矩阵
            intrinsics_obj = o3d.camera.PinholeCameraIntrinsic(1440, 1080, fx, fy, cx, cy)
            pixels, depths, valid_indices = project_points_to_image(points_3d, intrinsics_obj)

        if len(pixels) == 0:
            print("    [调试] 3D点投影到2D失败")
            return {'type': 'none', 'points': np.empty((0, 3))}

        print(f"    [调试] 成功投影{len(pixels)}个3D点到2D，有效点索引范围: {valid_indices.min()}-{valid_indices.max()}")

        # 为每个环形关键点找到对应的3D点
        ring_points_3d = []
        search_radius = 40.0  # 增加搜索半径到40像素

        for i, point_2d in enumerate(ring_points_2d):
            # 计算所有2D投影点到该关键点的距离
            distances = np.linalg.norm(pixels - point_2d, axis=1)

            # 找到搜索半径内的点
            close_mask = distances < search_radius

            if np.any(close_mask):
                close_distances = distances[close_mask]
                close_indices = valid_indices[close_mask]  # 使用有效索引映射回原始点云

                # 🔧 改进：使用距离加权平均而不是只选最近的点
                if len(close_distances) >= 3:
                    # 选择最近的3-5个点进行加权平均
                    num_candidates = min(5, len(close_distances))
                    closest_local_indices = np.argsort(close_distances)[:num_candidates]
                    closest_global_indices = close_indices[closest_local_indices]
                    closest_distances = close_distances[closest_local_indices]

                    # 距离加权平均
                    weights = 1.0 / (closest_distances + 1e-6)
                    weights = weights / np.sum(weights)

                    weighted_point = np.average(points_3d[closest_global_indices], weights=weights, axis=0)
                    ring_points_3d.append(weighted_point)

                    if i < 3:  # 只打印前几个点的调试信息
                        print(f"    [调试] 环形点{i}: 2D=({point_2d[0]:.1f},{point_2d[1]:.1f}), 找到{np.sum(close_mask)}个候选点, 使用{num_candidates}个点加权平均")
                else:
                    # 点数较少，直接选择最近的点
                    nearest_local_idx = np.argmin(close_distances)
                    nearest_global_idx = close_indices[nearest_local_idx]
                    ring_points_3d.append(points_3d[nearest_global_idx])

                    if i < 3:
                        print(f"    [调试] 环形点{i}: 2D=({point_2d[0]:.1f},{point_2d[1]:.1f}), 找到{np.sum(close_mask)}个候选点, 使用最近点")
            else:
                if i < 3:
                    print(f"    [调试] 环形点{i}: 2D=({point_2d[0]:.1f},{point_2d[1]:.1f}), 未找到候选3D点")

        if not ring_points_3d:
            print("    [调试] 未找到任何对应的3D环形点")
            return {'type': 'none', 'points': np.empty((0, 3))}

        ring_points_3d = np.array(ring_points_3d)
        print(f"    [调试] 成功获得{len(ring_points_3d)}个3D环形点")

        # 计算环形结构的中心和半径
        center_3d = np.mean(ring_points_3d, axis=0)
        distances_from_center = [np.linalg.norm(pt - center_3d) for pt in ring_points_3d]
        avg_radius = np.mean(distances_from_center)

        return {
            'type': '3d_ring',
            'points': ring_points_3d,
            'center': center_3d,
            'radius': avg_radius,
            'num_points': len(ring_points_3d)
        }

    def extract_target_ring_3d(self, target_pcd: 'o3d.geometry.PointCloud', source_ring_ref: Dict[str, Any]) -> Dict[str, Any]:
        """
        在目标点云中构建对应的3D环形结构
        """
        points_3d = np.asarray(target_pcd.points)
        if len(points_3d) < 10:
            return {'type': 'none', 'points': np.empty((0, 3))}

        print(f"    [调试] 目标点云有 {len(points_3d)} 个点，开始构建环形结构")

        # 使用3D点云的主要结构（假设限位器围成某种规则几何形状）
        center_3d = np.mean(points_3d, axis=0)

        # 计算到中心的距离，找到可能的环形结构
        distances = np.linalg.norm(points_3d - center_3d, axis=1)

        # 选择距离在一定范围内的点（可能代表环形结构）
        distance_percentiles = np.percentile(distances, [20, 80])
        ring_mask = (distances >= distance_percentiles[0]) & (distances <= distance_percentiles[1])

        candidate_points = points_3d[ring_mask]

        if len(candidate_points) < 6:
            print("    [调试] 候选环形点数不足")
            return {'type': 'none', 'points': np.empty((0, 3))}

        # 使用聚类或采样方法选择环形关键点
        # 简化方法：在XY平面投影，按角度均匀采样
        try:
            # 投影到主平面（假设Z是垂直方向）
            xy_points = candidate_points[:, :2]
            xy_center = np.mean(xy_points, axis=0)

            # 计算极角
            angles = np.arctan2(xy_points[:, 1] - xy_center[1], xy_points[:, 0] - xy_center[0])

            # 按角度排序
            sorted_indices = np.argsort(angles)
            sorted_points = candidate_points[sorted_indices]

            # 均匀采样环形关键点
            num_target_points = min(max(6, len(source_ring_ref.get('points', []))), len(sorted_points))
            step = len(sorted_points) // num_target_points
            ring_indices = [i * step for i in range(num_target_points)]

            target_ring_points = sorted_points[ring_indices]

            # 计算环形参数
            ring_center = np.mean(target_ring_points, axis=0)
            ring_radius = np.mean([np.linalg.norm(pt - ring_center) for pt in target_ring_points])

            print(f"    [调试] 目标环形结构: {len(target_ring_points)}个点, 半径={ring_radius:.3f}m")

            return {
                'type': '3d_ring',
                'points': target_ring_points,
                'center': ring_center,
                'radius': ring_radius,
                'num_points': len(target_ring_points)
            }

        except Exception as e:
            print(f"    [调试] 目标环形结构构建失败: {e}")
            return {'type': 'none', 'points': np.empty((0, 3))}

    def match_3d_rings(self, source_ring: Dict[str, Any], target_ring: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        """
        匹配两个3D环形结构并计算变换矩阵 - 改进版本

        Args:
            source_ring: 源环形结构
            target_ring: 目标环形结构

        Returns:
            transform_matrix: 4x4变换矩阵
            confidence: 匹配置信度
        """
        if source_ring['type'] == 'none' or target_ring['type'] == 'none':
            print("    [调试] 环形结构为空，无法进行匹配")
            return np.eye(4), 0.0

        if len(source_ring['points']) < 3 or len(target_ring['points']) < 3:
            print("    [调试] 环形结构点数不足，无法进行匹配")
            return np.eye(4), 0.0

        print("    [调试] 开始3D环形结构匹配...")

        src_points = source_ring['points']
        tgt_points = target_ring['points']
        src_center = source_ring['center']
        tgt_center = target_ring['center']
        src_radius = source_ring['radius']
        tgt_radius = target_ring['radius']

        print(f"    [调试] 源环形: 中心={src_center}, 半径={src_radius:.3f}, 点数={len(src_points)}")
        print(f"    [调试] 目标环形: 中心={tgt_center}, 半径={tgt_radius:.3f}, 点数={len(tgt_points)}")

        # 🔧 关键修复：使用更严格的环形匹配算法
        best_transform, best_confidence = self._match_rings_with_rotation_alignment(
            src_points, tgt_points, src_center, tgt_center, src_radius, tgt_radius
        )

        return best_transform, best_confidence

    def _match_rings_with_rotation_alignment(self, src_points: np.ndarray, tgt_points: np.ndarray,
                                           src_center: np.ndarray, tgt_center: np.ndarray,
                                           src_radius: float, tgt_radius: float) -> Tuple[np.ndarray, float]:
        """改进的环形匹配，包含旋转对齐"""
        
        # 🔧 修复1：半径差异过大时直接拒绝
        scale_factor = tgt_radius / (src_radius + 1e-6)
        if scale_factor < 0.5 or scale_factor > 2.0:
            print(f"    [调试] 半径差异过大，缩放因子={scale_factor:.3f}，拒绝匹配")
            return np.eye(4), 0.0

        print(f"    [调试] 缩放因子: {scale_factor:.3f}")

        # 🔧 修复2：尝试多种环形点对应关系
        best_transform = np.eye(4)
        best_confidence = 0.0
        
        # 尝试不同的起始点偏移，找到最佳匹配
        num_src = len(src_points)
        num_tgt = len(tgt_points)
        
        # 如果点数不匹配，选择较少的作为基准
        if num_src != num_tgt:
            print(f"    [调试] 环形点数不匹配: 源={num_src}, 目标={num_tgt}")
            min_points = min(num_src, num_tgt)
            # 重新采样到相同点数
            src_indices = np.linspace(0, num_src-1, min_points, dtype=int)
            tgt_indices = np.linspace(0, num_tgt-1, min_points, dtype=int)
            src_sampled = src_points[src_indices]
            tgt_sampled = tgt_points[tgt_indices]
        else:
            src_sampled = src_points
            tgt_sampled = tgt_points
            min_points = num_src

        print(f"    [调试] 使用{min_points}个匹配点进行环形对齐")

        # 🔧 修复3：尝试多种旋转偏移
        max_offset_tries = min(8, min_points)  # 限制尝试次数
        for offset in range(max_offset_tries):
            # 建立对应关系：源环形的第i个点对应目标环形的第(i+offset)%N个点
            tgt_reordered = np.roll(tgt_sampled, offset, axis=0)
            
            # 使用Kabsch算法计算最优变换
            transform, conf = self._kabsch_with_scaling(src_sampled, tgt_reordered, 
                                                       src_center, tgt_center, scale_factor)
            
            if conf > best_confidence:
                best_confidence = conf
                best_transform = transform
                print(f"    [调试] 偏移{offset}: 改进置信度至 {conf:.3f}")

        print(f"    [调试] 最佳环形匹配置信度: {best_confidence:.3f}")
        
        # 🔧 修复4：严格的置信度阈值
        if best_confidence < 0.6:  # 提高阈值
            print(f"    [调试] 环形匹配置信度过低({best_confidence:.3f} < 0.6)，使用简化匹配")
            return self._simple_center_scale_match(src_center, tgt_center, scale_factor)
        
        return best_transform, best_confidence

    def _kabsch_with_scaling(self, src_points: np.ndarray, tgt_points: np.ndarray,
                           src_center: np.ndarray, tgt_center: np.ndarray, 
                           scale_factor: float) -> Tuple[np.ndarray, float]:
        """使用带缩放的Kabsch算法计算最优刚体变换"""
        try:
            # 中心化点集
            src_centered = src_points - src_center
            tgt_centered = tgt_points - tgt_center
            
            # 应用缩放到源点
            src_scaled = src_centered * scale_factor
            
            # Kabsch算法求解旋转矩阵
            H = src_scaled.T @ tgt_centered
            U, S, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            
            # 确保右手坐标系
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T
            
            # 计算平移：t = tgt_center - R @ (scale * src_center)
            t = tgt_center - R @ (scale_factor * src_center)
            
            # 构建完整变换矩阵
            transform = np.eye(4)
            transform[:3, :3] = R * scale_factor  # 旋转+缩放
            transform[:3, 3] = t
            
            # 评估变换质量
            src_homo = np.hstack([src_points, np.ones((len(src_points), 1))])
            transformed_src = (transform @ src_homo.T).T[:, :3]
            
            # 计算对应点误差
            point_errors = np.linalg.norm(transformed_src - tgt_points, axis=1)
            rmse = np.sqrt(np.mean(point_errors**2))
            max_error = np.max(point_errors)
            
            # 严格的置信度计算
            rmse_conf = 1.0 / (1.0 + rmse * 50)  # RMSE越小置信度越高
            max_error_conf = 1.0 / (1.0 + max_error * 20)  # 最大误差越小置信度越高
            
            # 综合置信度，两个条件都要满足
            confidence = 0.7 * rmse_conf + 0.3 * max_error_conf
            
            print(f"    [调试] Kabsch匹配: RMSE={rmse:.4f}, 最大误差={max_error:.4f}, 置信度={confidence:.3f}")
            
            return transform, float(confidence)
            
        except Exception as e:
            print(f"    [调试] Kabsch算法失败: {e}")
            return np.eye(4), 0.0

    def _simple_center_scale_match(self, src_center: np.ndarray, tgt_center: np.ndarray, 
                                 scale_factor: float) -> Tuple[np.ndarray, float]:
        """简化的中心+缩放匹配作为后备方案"""
        transform = np.eye(4)
        transform[:3, :3] = scale_factor * np.eye(3)
        transform[:3, 3] = tgt_center - scale_factor * src_center
        
        # 给予较低但非零的置信度
        confidence = 0.3
        print(f"    [调试] 使用简化匹配，置信度={confidence:.3f}")
        
        return transform, confidence

    def _save_linear_fit_debug_image(self, image_path: str, centers_2d: np.ndarray,
                                   line_2d: Dict[str, Any], prefix: str):
        """保存线性拟合调试图像"""
        try:
            import cv2
            image = cv2.imread(image_path)
            if image is None:
                print(f"    [调试] 无法读取图像: {image_path}")
                return

            # 绘制中心点
            for i, center in enumerate(centers_2d):
                cx, cy = map(int, center)
                cv2.circle(image, (cx, cy), 8, (0, 0, 255), -1)  # 红色圆点
                cv2.putText(image, f'{i}', (cx+10, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # 绘制拟合线段
            if line_2d['type'] != 'none' and 'start' in line_2d and 'end' in line_2d:
                start = tuple(map(int, line_2d['start']))
                end = tuple(map(int, line_2d['end']))

                # 确保坐标在图像范围内
                h, w = image.shape[:2]
                start = (max(0, min(w-1, start[0])), max(0, min(h-1, start[1])))
                end = (max(0, min(w-1, end[0])), max(0, min(h-1, end[1])))

                cv2.line(image, start, end, (0, 255, 0), 3)  # 绿色线段

                # 标注线段信息
                mid_point = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
                length = line_2d.get('length', 0)
                cv2.putText(image, f'L={length:.1f}px',
                           (mid_point[0], mid_point[1]-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 添加方向信息
                direction = line_2d.get('direction', np.array([0, 0]))
                if len(direction) >= 2:
                    angle = np.arctan2(direction[1], direction[0]) * 180 / np.pi
                    cv2.putText(image, f'Angle={angle:.1f}°',
                               (mid_point[0], mid_point[1]+20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # 保存图像
            output_path = self.debug_dir / f"{prefix}_linear_fit_{Path(image_path).stem}.png"
            success = cv2.imwrite(str(output_path), image)
            if success:
                print(f"    [调试] 已保存线性拟合图像: {output_path}")
            else:
                print(f"    [调试] 保存线性拟合图像失败: {output_path}")

        except Exception as e:
            print(f"    [调试] 保存线性拟合图像失败: {e}")
            import traceback
            traceback.print_exc()

    def _save_3d_rings_debug_info(self, source_pcd_roi: 'o3d.geometry.PointCloud',
                                 target_pcd_roi: 'o3d.geometry.PointCloud',
                                 source_ring_3d: Dict[str, Any],
                                 target_ring_3d: Dict[str, Any],
                                 transform_matrix: np.ndarray,
                                 prefix: str):
        """保存3D环形结构和变换的调试信息"""
        try:
            # 保存详细的调试文本信息
            debug_text_path = self.debug_dir / f"{prefix}_3d_rings_debug.txt"
            with open(debug_text_path, 'w', encoding='utf-8') as f:
                f.write("3D环形结构配准调试信息\n")
                f.write("=" * 50 + "\n")
                f.write(f"时间戳: {prefix}\n\n")

                f.write("源点云信息:\n")
                f.write(f"  点数: {len(source_pcd_roi.points)}\n")
                if source_ring_3d['type'] != 'none':
                    f.write(f"  环形半径: {source_ring_3d.get('radius', 0):.3f}m\n")
                    f.write(f"  环形中心: {source_ring_3d.get('center', 'N/A')}\n")
                    f.write(f"  环形关键点数: {source_ring_3d.get('num_points', 0)}\n")
                f.write("\n")

                f.write("目标点云信息:\n")
                f.write(f"  点数: {len(target_pcd_roi.points)}\n")
                if target_ring_3d['type'] != 'none':
                    f.write(f"  环形半径: {target_ring_3d.get('radius', 0):.3f}m\n")
                    f.write(f"  环形中心: {target_ring_3d.get('center', 'N/A')}\n")
                    f.write(f"  环形关键点数: {target_ring_3d.get('num_points', 0)}\n")
                f.write("\n")

                f.write("变换矩阵:\n")
                for i, row in enumerate(transform_matrix):
                    f.write(f"  [{' '.join(f'{x:8.4f}' for x in row)}]\n")
                f.write("\n")

                # 计算环形匹配验证
                if (source_ring_3d['type'] != 'none' and target_ring_3d['type'] != 'none'):
                    src_center = source_ring_3d['center']
                    tgt_center = target_ring_3d['center']
                    src_radius = source_ring_3d['radius']
                    tgt_radius = target_ring_3d['radius']

                    # 测试变换后的源中心点
                    src_center_homo = np.append(src_center, 1.0)
                    transformed_src_center = (transform_matrix @ src_center_homo)[:3]
                    center_error = np.linalg.norm(transformed_src_center - tgt_center)

                    f.write("环形匹配验证:\n")
                    f.write(f"  源环形: 中心={src_center}, 半径={src_radius:.3f}m\n")
                    f.write(f"  目标环形: 中心={tgt_center}, 半径={tgt_radius:.3f}m\n")
                    f.write(f"  变换后源中心: {transformed_src_center}\n")
                    f.write(f"  中心点误差: {center_error:.6f}m\n")
                    f.write(f"  半径比例: {tgt_radius/src_radius:.3f}\n")

            print(f"    [调试] 已保存3D环形调试信息: {debug_text_path}")

        except Exception as e:
            print(f"    [调试] 保存3D环形调试信息失败: {e}")

    def fit_linear_structure_2d(self, centers_2d: np.ndarray, weights: np.ndarray) -> Dict[str, Any]:
        """
        在2D图像平面拟合线性结构 - 简化版本
        """
        if len(centers_2d) < 2:
            print("    [调试] 点数不足，无法拟合线性结构")
            return {'type': 'none', 'points': centers_2d}
            
        if len(centers_2d) == 2:
            # 两个点直接连线
            print("    [调试] 两点直线拟合")
            return {
                'type': 'line_segment',
                'points': centers_2d,
                'start': centers_2d[0],
                'end': centers_2d[1],
                'direction': centers_2d[1] - centers_2d[0],
                'length': np.linalg.norm(centers_2d[1] - centers_2d[0])
            }
            
        # 多个点用简单的加权最小二乘拟合
        return self._fit_weighted_least_squares_2d(centers_2d, weights)
        
    def _fit_weighted_least_squares_2d(self, centers_2d: np.ndarray, weights: np.ndarray) -> Dict[str, Any]:
        """简化的加权最小二乘拟合"""
        try:
            # 计算加权中心
            center = np.average(centers_2d, weights=weights, axis=0)
            
            # 计算主方向 - 简化版本
            centered_points = centers_2d - center
            
            # 计算加权协方差矩阵
            cov_matrix = np.zeros((2, 2))
            total_weight = np.sum(weights)
            for i, point in enumerate(centered_points):
                cov_matrix += weights[i] * np.outer(point, point)
            cov_matrix /= total_weight
            
            # 特征值分解
            eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
            main_direction = eigenvecs[:, np.argmax(eigenvals)]
            
            # 投影到主方向求范围
            projections = np.dot(centered_points, main_direction)
            proj_min, proj_max = np.min(projections), np.max(projections)
            
            start_point = center + proj_min * main_direction
            end_point = center + proj_max * main_direction
            
            print(f"    [调试] 拟合线段: 长度={proj_max - proj_min:.2f}, 主特征值={eigenvals[1]:.2f}")
            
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
            
        except Exception as e:
            print(f"    [调试] 线性拟合失败: {e}")
            return {'type': 'none', 'points': centers_2d}
            
    def project_line_to_3d(self, line_2d: Dict[str, Any], point_cloud: o3d.geometry.PointCloud) -> Dict[str, Any]:
        """
        将2D线性结构投影到3D点云 - 改进版本
        """
        if line_2d['type'] == 'none' or len(line_2d['points']) == 0:
            return {'type': 'none', 'points': np.empty((0, 3))}
            
        points_3d = np.asarray(point_cloud.points)
        if len(points_3d) == 0:
            return {'type': 'none', 'points': np.empty((0, 3))}
            
        print(f"    [调试] 开始2D到3D投影，点云有{len(points_3d)}个点")
        
        # 将3D点投影到2D
        if hasattr(self.K, 'intrinsic_matrix'):
            # 如果是Open3D的PinholeCameraIntrinsic对象
            pixels, depths, valid_indices = project_points_to_image(points_3d, self.K)
        else:
            # 如果是numpy矩阵，需要转换为Open3D对象
            import open3d as o3d
            # 从矩阵中提取参数，创建Open3D内参对象
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]
            # 使用默认图像尺寸，因为project_points_to_image只需要内参矩阵
            intrinsics_obj = o3d.camera.PinholeCameraIntrinsic(1440, 1080, fx, fy, cx, cy)
            pixels, depths, valid_indices = project_points_to_image(points_3d, intrinsics_obj)

        if len(pixels) == 0:
            print("    [调试] 3D点投影到2D失败")
            return {'type': 'none', 'points': np.empty((0, 3))}

        print(f"    [调试] 成功投影{len(pixels)}个3D点到2D")

        # 沿着2D线段采样点
        start_2d = line_2d['start']
        end_2d = line_2d['end']

        # 采样更多点以获得更好的3D投影
        num_samples = 20
        t_vals = np.linspace(0, 1, num_samples)
        sample_points_2d = np.array([start_2d + t * (end_2d - start_2d) for t in t_vals])

        print(f"    [调试] 沿2D线段采样{num_samples}个点")

        # 为每个2D采样点找到最近的3D点
        sample_points_3d = []
        search_radius = 30.0  # 像素半径

        for i, point_2d in enumerate(sample_points_2d):
            # 计算所有2D投影点到该采样点的距离
            distances = np.linalg.norm(pixels - point_2d, axis=1)

            # 找到搜索半径内的点
            close_mask = distances < search_radius

            if np.any(close_mask):
                # 选择最近的点
                close_distances = distances[close_mask]
                close_indices = valid_indices[close_mask]
                nearest_local_idx = np.argmin(close_distances)
                nearest_global_idx = close_indices[nearest_local_idx]
                sample_points_3d.append(points_3d[nearest_global_idx])

                if i < 5:  # 只打印前几个点的调试信息
                    print(f"    [调试] 采样点{i}: 2D=({point_2d[0]:.1f},{point_2d[1]:.1f}), 找到{np.sum(close_mask)}个候选3D点")
            else:
                if i < 5:
                    print(f"    [调试] 采样点{i}: 2D=({point_2d[0]:.1f},{point_2d[1]:.1f}), 未找到候选3D点")
                    
        if not sample_points_3d:
            print("    [调试] 未找到任何对应的3D点")
            return {'type': 'none', 'points': np.empty((0, 3))}
            
        sample_points_3d = np.array(sample_points_3d)
        print(f"    [调试] 成功获得{len(sample_points_3d)}个3D采样点")
        
        # 在3D空间拟合线段
        return self._fit_3d_line_simple(sample_points_3d, line_2d)
        
    def _fit_3d_line_simple(self, points_3d: np.ndarray, line_2d_ref: Dict[str, Any]) -> Dict[str, Any]:
        """简化的3D线段拟合"""
        if len(points_3d) < 2:
            return {'type': 'none', 'points': points_3d}
            
        # 计算质心和主方向
        centroid = np.mean(points_3d, axis=0)
        
        if len(points_3d) == 2:
            # 两个点直接连线
            direction = points_3d[1] - points_3d[0]
            direction = direction / np.linalg.norm(direction)
            start_point = points_3d[0]
            end_point = points_3d[1]
        else:
            # 多个点用PCA找主方向
            centered_points = points_3d - centroid
            cov_matrix = np.cov(centered_points.T)
            eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
            direction = eigenvecs[:, np.argmax(eigenvals)]
            
            # 投影到主方向求端点
            projections = np.dot(centered_points, direction)
            proj_min, proj_max = np.min(projections), np.max(projections)
            start_point = centroid + proj_min * direction
            end_point = centroid + proj_max * direction
            
        line_length = np.linalg.norm(end_point - start_point)
        print(f"    [调试] 3D线段拟合完成，长度={line_length:.3f}m")
        
        return {
            'type': '3d_line',
            'points': points_3d,
            'centroid': centroid,
            'start': start_point,
            'end': end_point,
            'direction': direction,
            'length': line_length,
            'line_2d_ref': line_2d_ref
        }

    def _extract_target_line_3d(self, target_pcd: o3d.geometry.PointCloud, source_line_ref: Dict[str, Any]) -> Dict[str, Any]:
        """
        在目标点云中提取线性结构的简化方法
        """
        points_3d = np.asarray(target_pcd.points)
        if len(points_3d) < 10:
            return {'type': 'none', 'points': np.empty((0, 3))}
        
        print(f"    [调试] 目标点云有 {len(points_3d)} 个点，开始提取线性结构")
        
        # 简化方法：使用PCA找到主方向
        centroid = np.mean(points_3d, axis=0)
        centered_points = points_3d - centroid
        
        cov_matrix = np.cov(centered_points.T)
        eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
        main_direction = eigenvecs[:, np.argmax(eigenvals)]
        
        # 投影到主方向
        projections = np.dot(centered_points, main_direction)
        proj_min, proj_max = np.min(projections), np.max(projections)
        
        # 沿主方向采样点
        num_samples = min(20, len(points_3d) // 5)
        t_vals = np.linspace(proj_min, proj_max, num_samples)
        
        sample_points_3d = []
        for t in t_vals:
            target_point = centroid + t * main_direction
            # 找到最近的实际点
            distances = np.linalg.norm(points_3d - target_point, axis=1)
            closest_idx = np.argmin(distances)
            sample_points_3d.append(points_3d[closest_idx])
            
        sample_points_3d = np.array(sample_points_3d)
        
        # 去重
        unique_indices = []
        for i, point in enumerate(sample_points_3d):
            is_unique = True
            for j in unique_indices:
                if np.linalg.norm(point - sample_points_3d[j]) < 0.01:  # 1cm阈值
                    is_unique = False
                    break
            if is_unique:
                unique_indices.append(i)
                
        sample_points_3d = sample_points_3d[unique_indices]
        
        if len(sample_points_3d) < 2:
            return {'type': 'none', 'points': sample_points_3d}
            
        # 重新计算线段参数
        centroid = np.mean(sample_points_3d, axis=0)
        if len(sample_points_3d) == 2:
            start_point = sample_points_3d[0]
            end_point = sample_points_3d[1]
            direction = end_point - start_point
            direction = direction / np.linalg.norm(direction)
        else:
            centered = sample_points_3d - centroid
            cov = np.cov(centered.T)
            evals, evecs = np.linalg.eigh(cov)
            direction = evecs[:, np.argmax(evals)]
            
            proj = np.dot(centered, direction)
            proj_min, proj_max = np.min(proj), np.max(proj)
            start_point = centroid + proj_min * direction
            end_point = centroid + proj_max * direction
            
        line_length = np.linalg.norm(end_point - start_point)
        print(f"    [调试] 目标线性结构提取完成，长度={line_length:.3f}m，采样点数={len(sample_points_3d)}")
        
        return {
            'type': '3d_line',
            'points': sample_points_3d,
            'centroid': centroid,
            'start': start_point,
            'end': end_point,
            'direction': direction,
            'length': line_length
        }
        
    def match_3d_lines_simple(self, source_line: Dict[str, Any], target_line: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        """
        简化的3D线段匹配 - 计算从源到目标的变换矩阵
        """
        if source_line['type'] == 'none' or target_line['type'] == 'none':
            print("    [调试] 线性结构为空，返回单位变换")
            return np.eye(4), 0.0

        if len(source_line['points']) < 2 or len(target_line['points']) < 2:
            print("    [调试] 3D线段点数不足")
            return np.eye(4), 0.0

        print("    [调试] 开始3D线段匹配...")

        # 提取线段参数
        src_start = source_line['start']
        src_end = source_line['end']
        src_center = source_line['centroid']
        src_direction = source_line['direction']

        tgt_start = target_line['start']
        tgt_end = target_line['end']
        tgt_center = target_line['centroid']
        tgt_direction = target_line['direction']

        print(f"    [调试] 源线段: 长度={source_line['length']:.3f}, 中心={src_center}")
        print(f"    [调试] 目标线段: 长度={target_line['length']:.3f}, 中心={tgt_center}")

        # 修复：计算源→目标的变换（不是目标→源）
        # 方法1: 基于端点匹配（两种对应关系） - 源→目标
        transform1, conf1 = self._match_by_endpoints_simple(src_start, src_end, tgt_start, tgt_end)
        transform2, conf2 = self._match_by_endpoints_simple(src_start, src_end, tgt_end, tgt_start)

        # 方法2: 基于中心和方向匹配 - 源→目标
        transform3, conf3 = self._match_by_center_direction_simple(src_center, src_direction, tgt_center, tgt_direction)

        # 选择最佳变换
        candidates = [
            (transform1, conf1, "端点匹配1"),
            (transform2, conf2, "端点匹配2"),
            (transform3, conf3, "中心方向匹配")
        ]

        best_transform, best_conf, best_method = max(candidates, key=lambda x: x[1])

        print(f"    [调试] 最佳匹配方法: {best_method}, 置信度: {best_conf:.4f}")

        # 详细的变换矩阵调试信息
        print(f"    [调试] 变换矩阵:")
        print(f"    [调试] 旋转部分:\n{best_transform[:3, :3]}")
        print(f"    [调试] 平移部分: {best_transform[:3, 3]}")

        # 分析旋转角度
        rotation_matrix = best_transform[:3, :3]
        # 计算绕Z轴的旋转角度（假设主要是平面旋转）
        angle_z = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]) * 180 / np.pi
        print(f"    [调试] 估计Z轴旋转角度: {angle_z:.2f}度")

        # 验证变换矩阵是源→目标的方向
        # 测试：将源中心点变换后应该接近目标中心点
        src_center_homo = np.append(src_center, 1.0)
        transformed_src_center = (best_transform @ src_center_homo)[:3]
        center_error = np.linalg.norm(transformed_src_center - tgt_center)
        print(f"    [调试] 变换验证: 源中心变换后误差={center_error:.6f}m")

        # 详细的中心点信息
        print(f"    [调试] 源中心点: {src_center}")
        print(f"    [调试] 目标中心点: {tgt_center}")
        print(f"    [调试] 变换后的源中心点: {transformed_src_center}")

        # 测试线段端点变换
        if 'start' in source_line and 'end' in source_line:
            src_start_homo = np.append(src_start, 1.0)
            src_end_homo = np.append(src_end, 1.0)
            transformed_src_start = (best_transform @ src_start_homo)[:3]
            transformed_src_end = (best_transform @ src_end_homo)[:3]

            print(f"    [调试] 源线段端点: start={src_start}, end={src_end}")
            print(f"    [调试] 目标线段端点: start={tgt_start}, end={tgt_end}")
            print(f"    [调试] 变换后源线段端点: start={transformed_src_start}, end={transformed_src_end}")

            # 计算端点误差
            start_error = np.linalg.norm(transformed_src_start - tgt_start)
            end_error = np.linalg.norm(transformed_src_end - tgt_end)
            print(f"    [调试] 端点误差: start={start_error:.6f}m, end={end_error:.6f}m")

        if center_error > 0.5:  # 如果误差过大，给出警告但不改变方向
            print(f"    [警告] 变换精度较低，中心点误差: {center_error:.3f}m")
            # 降低置信度而不是改变变换方向
            best_conf = best_conf * 0.5

        return best_transform, best_conf
        
    def _match_by_endpoints_simple(self, src_start: np.ndarray, src_end: np.ndarray,
                                  tgt_start: np.ndarray, tgt_end: np.ndarray) -> Tuple[np.ndarray, float]:
        """基于端点的改进匹配，包含旋转和平移"""
        try:
            # ⚠️ 关键修复：确保计算的是源→目标的变换矩阵
            # 使用端点对计算完整的刚体变换
            src_points = np.array([src_start, src_end])
            tgt_points = np.array([tgt_start, tgt_end])

            # 计算中心
            src_center = np.mean(src_points, axis=0)
            tgt_center = np.mean(tgt_points, axis=0)

            # 中心化点
            src_centered = src_points - src_center
            tgt_centered = tgt_points - tgt_center

            # 计算旋转矩阵（使用Kabsch算法的简化版本）
            # 对于两个点的情况，我们计算方向向量的旋转
            src_vec = src_end - src_start
            tgt_vec = tgt_end - tgt_start

            # 归一化方向向量
            src_vec_norm = src_vec / (np.linalg.norm(src_vec) + 1e-8)
            tgt_vec_norm = tgt_vec / (np.linalg.norm(tgt_vec) + 1e-8)

            print(f"    [调试] 端点匹配 - 源方向: {src_vec_norm}")
            print(f"    [调试] 端点匹配 - 目标方向: {tgt_vec_norm}")

            # 计算旋转矩阵
            dot_product = np.dot(src_vec_norm, tgt_vec_norm)
            print(f"    [调试] 端点匹配 - 方向点积: {dot_product:.6f}")

            if abs(dot_product) > 0.99999:  # 向量几乎平行
                if dot_product > 0:
                    rotation_matrix = np.eye(3)  # 同向
                    print(f"    [调试] 端点匹配 - 使用单位旋转矩阵")
                else:
                    # 反向，需要180度旋转
                    rotation_axis = self._find_perpendicular_vector(src_vec_norm)
                    rotation_matrix = self._rotation_matrix_around_axis(rotation_axis, np.pi)
                    print(f"    [调试] 端点匹配 - 使用180度旋转")
            else:
                # 计算旋转轴和角度
                rotation_axis = np.cross(src_vec_norm, tgt_vec_norm)
                rotation_axis = rotation_axis / (np.linalg.norm(rotation_axis) + 1e-8)
                angle = np.arccos(np.clip(abs(dot_product), -1.0, 1.0))
                rotation_matrix = self._rotation_matrix_around_axis(rotation_axis, angle)
                print(f"    [调试] 端点匹配 - 旋转轴: {rotation_axis}, 角度: {angle*180/np.pi:.2f}度")

            # 计算平移：T = tgt_center - R * src_center
            rotated_src_center = rotation_matrix @ src_center
            translation = tgt_center - rotated_src_center

            print(f"    [调试] 端点匹配 - 平移向量: {translation}")

            # 构建变换矩阵
            transform = np.eye(4)
            transform[:3, :3] = rotation_matrix
            transform[:3, 3] = translation

            # 评估变换质量
            src_homo = np.hstack([src_points, np.ones((2, 1))])
            transformed_src = (transform @ src_homo.T).T[:, :3]

            error1 = np.linalg.norm(transformed_src[0] - tgt_start)
            error2 = np.linalg.norm(transformed_src[1] - tgt_end)
            avg_error = (error1 + error2) / 2

            print(f"    [调试] 端点匹配 - 变换后误差: start={error1:.6f}, end={error2:.6f}, avg={avg_error:.6f}")

            # 改进的置信度计算
            # 考虑旋转对齐程度和位置误差
            rotation_alignment = abs(dot_product)
            position_confidence = 1.0 / (1.0 + avg_error * 10)  # 增加位置误差的权重
            confidence = 0.7 * rotation_alignment + 0.3 * position_confidence

            print(f"    [调试] 端点匹配: 旋转对齐={rotation_alignment:.3f}, 位置置信度={position_confidence:.3f}, 综合置信度={confidence:.3f}")

            return transform, float(confidence)

        except Exception as e:
            print(f"    [调试] 端点匹配失败: {e}")
            import traceback
            traceback.print_exc()
            return np.eye(4), 0.0

    def _find_perpendicular_vector(self, v: np.ndarray) -> np.ndarray:
        """找到垂直于给定向量的单位向量"""
        v = v / (np.linalg.norm(v) + 1e-8)

        # 选择一个不平行的向量
        if abs(v[0]) < 0.9:
            temp = np.array([1, 0, 0])
        else:
            temp = np.array([0, 1, 0])

        # 计算叉积得到垂直向量
        perp = np.cross(v, temp)
        perp_norm = np.linalg.norm(perp)
        if perp_norm < 1e-8:
            # 如果第一个向量平行，尝试另一个
            temp = np.array([0, 0, 1]) if abs(v[2]) < 0.9 else np.array([1, 0, 0])
            perp = np.cross(v, temp)
            perp_norm = np.linalg.norm(perp)

        perp = perp / (perp_norm + 1e-8)
        return perp

    def _rotation_matrix_around_axis(self, axis: np.ndarray, angle: float) -> np.ndarray:
        """绕任意轴旋转的旋转矩阵（Rodriguez公式）"""
        axis = axis / (np.linalg.norm(axis) + 1e-8)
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

    def _match_by_center_direction_simple(self, src_center: np.ndarray, src_direction: np.ndarray,
                                         tgt_center: np.ndarray, tgt_direction: np.ndarray) -> Tuple[np.ndarray, float]:
        """基于中心和方向的改进匹配，包含完整的旋转计算"""
        try:
            # 归一化方向向量
            src_direction = src_direction / (np.linalg.norm(src_direction) + 1e-8)
            tgt_direction = tgt_direction / (np.linalg.norm(tgt_direction) + 1e-8)

            # 计算方向对齐程度
            dot_product = np.dot(src_direction, tgt_direction)
            print(f"    [调试] 中心方向匹配 - 方向点积: {dot_product:.6f}")

            if abs(dot_product) < 0.1:  # 方向差异太大
                print(f"    [调试] 方向差异过大: {abs(dot_product):.3f} < 0.1")
                return np.eye(4), 0.0

            # 🔧 修复：选择更好的方向对应关系
            # 同时考虑正向和反向匹配，选择误差更小的
            forward_direction = tgt_direction
            backward_direction = -tgt_direction

            forward_dot = abs(np.dot(src_direction, forward_direction))
            backward_dot = abs(np.dot(src_direction, backward_direction))

            if backward_dot > forward_dot:
                tgt_direction = backward_direction
                dot_product = np.dot(src_direction, tgt_direction)
                print(f"    [调试] 选择反向匹配，新点积: {dot_product:.6f}")

            # 计算旋转矩阵
            if abs(abs(dot_product) - 1.0) < 0.001:  # 向量几乎平行
                if dot_product > 0:
                    rotation_matrix = np.eye(3)  # 同向
                    print(f"    [调试] 中心方向匹配 - 使用单位旋转矩阵")
                else:
                    # 反向，需要180度旋转
                    rotation_axis = self._find_perpendicular_vector(src_direction)
                    rotation_matrix = self._rotation_matrix_around_axis(rotation_axis, np.pi)
                    print(f"    [调试] 中心方向匹配 - 使用180度旋转")
            else:
                # 计算旋转轴和角度
                rotation_axis = np.cross(src_direction, tgt_direction)
                axis_norm = np.linalg.norm(rotation_axis)
                if axis_norm < 1e-8:
                    # 向量平行，使用单位矩阵
                    rotation_matrix = np.eye(3)
                    print(f"    [调试] 中心方向匹配 - 向量平行，使用单位矩阵")
                else:
                    rotation_axis = rotation_axis / axis_norm
                    angle = np.arccos(np.clip(abs(dot_product), -1.0, 1.0))
                    rotation_matrix = self._rotation_matrix_around_axis(rotation_axis, angle)
                    print(f"    [调试] 中心方向匹配 - 旋转轴: {rotation_axis}, 角度: {angle*180/np.pi:.2f}度")

            # 计算平移：T = tgt_center - R * src_center
            rotated_src_center = rotation_matrix @ src_center
            translation = tgt_center - rotated_src_center

            # 构建变换矩阵
            transform = np.eye(4)
            transform[:3, :3] = rotation_matrix
            transform[:3, 3] = translation

            # 🔧 修复：更严格的置信度计算
            # 测试变换后的方向对齐
            rotated_src_direction = rotation_matrix @ src_direction
            final_alignment = abs(np.dot(rotated_src_direction, tgt_direction))

            # 测试中心点变换
            transformed_center = rotation_matrix @ src_center + translation
            center_error = np.linalg.norm(transformed_center - tgt_center)

            # 🔧 关键修复：更严格的置信度计算
            # 只有当方向对齐度很高且中心误差很小时，才给高置信度
            direction_confidence = final_alignment
            position_confidence = 1.0 / (1.0 + center_error * 100)  # 增加位置误差的惩罚

            # 严格的综合置信度：两个条件都要满足
            if direction_confidence > 0.95 and center_error < 0.01:
                confidence = 0.9 * direction_confidence + 0.1 * position_confidence
            else:
                # 如果不满足严格条件，大幅降低置信度
                confidence = min(0.5, 0.5 * direction_confidence + 0.5 * position_confidence)

            print(f"    [调试] 中心方向匹配: 方向对齐={final_alignment:.3f}, 中心误差={center_error:.6f}, 置信度={confidence:.3f}")

            return transform, float(confidence)

        except Exception as e:
            print(f"    [调试] 中心方向匹配失败: {e}")
            import traceback
            traceback.print_exc()
            return np.eye(4), 0.0
            
    def _save_detection_debug_image(self, image_path: str, boxes: np.ndarray, centers: np.ndarray, 
                                   confidences: np.ndarray, prefix: str):
        """保存检测调试图像"""
        try:
            import cv2
            image = cv2.imread(image_path)
            if image is None:
                return
                
            # 绘制检测框和中心点
            for i, (box, center, conf) in enumerate(zip(boxes, centers, confidences)):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = map(int, center)
                
                # 绘制检测框
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # 绘制中心点
                cv2.circle(image, (cx, cy), 5, (0, 0, 255), -1)
                
                # 添加置信度标签
                cv2.putText(image, f'{conf:.2f}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
            # 如果有多个中心点，绘制连线
            if len(centers) >= 2:
                for i in range(len(centers) - 1):
                    pt1 = tuple(map(int, centers[i]))
                    pt2 = tuple(map(int, centers[i + 1]))
                    cv2.line(image, pt1, pt2, (255, 0, 0), 2)
                    
            # 保存图像
            output_path = self.debug_dir / f"{prefix}_{Path(image_path).stem}.png"
            cv2.imwrite(str(output_path), image)
            print(f"    [调试] 已保存调试图像: {output_path}")
            
        except Exception as e:
            print(f"    [调试] 保存调试图像失败: {e}")


def improved_linear_registration_pipeline(yolo_model, source_image_path: str, target_pcd_roi: o3d.geometry.PointCloud,
                                        source_pcd_roi: o3d.geometry.PointCloud, camera_intrinsics: np.ndarray, 
                                        camera_extrinsics: Optional[np.ndarray] = None,
                                        visualize: bool = False) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """
    改进的线性连接配准流水线 - 使用单张图像和ROI点云
    
    Args:
        yolo_model: YOLO模型实例
        source_image_path: 源图像路径
        target_pcd_roi: 目标点云ROI（已切割的模板）
        source_pcd_roi: 源点云ROI（已切割的待配准点云）
        camera_intrinsics: 相机内参矩阵
        camera_extrinsics: 相机外参矩阵
        visualize: 是否可视化
        
    Returns:
        transform_matrix: 4x4变换矩阵
        confidence: 匹配置信度
        debug_info: 调试信息字典
    """
    print("\n--- 改进的线性连接配准流水线 ---")
    
    # 初始化匹配器
    matcher = ImprovedLinearMatcher(camera_intrinsics, camera_extrinsics)
    debug_info = {}
    
    try:
        # 步骤1: 检测源图像中的限位器
        print("    > 步骤1: 检测源图像限位器...")
        src_boxes, src_confidences = get_yolo_boxes_with_confidence(yolo_model, source_image_path)
        
        if len(src_boxes) < 2:
            print(f"    ⚠️ 源图像检测到的限位器数量不足 ({len(src_boxes)}<2)")
            return np.eye(4), 0.0, {'error': 'insufficient_limiters'}
            
        print(f"    > 检测到 {len(src_boxes)} 个限位器")
        debug_info['detections'] = len(src_boxes)
        
        # 步骤2: 提取限位器环形结构并构建2D环形连接
        print("    > 步骤2: 提取限位器环形结构...")
        ring_points_2d, weights = matcher.extract_ring_structure_2d(src_boxes, src_confidences, source_image_path)

        if len(ring_points_2d) < 3:
            print("    ⚠️ 环形结构点数不足")
            return np.eye(4), 0.0, {'error': 'insufficient_ring_points'}

        print(f"    > 环形结构构建成功: {len(ring_points_2d)} 个关键点")
        debug_info['ring_2d'] = {'points': ring_points_2d, 'weights': weights}

        # 步骤3: 将2D环形结构投影到源点云3D空间
        print("    > 步骤3: 2D环形结构投影到源点云3D...")
        source_ring_3d = matcher.project_ring_to_3d(ring_points_2d, source_pcd_roi)

        if source_ring_3d['type'] == 'none':
            print("    ⚠️ 源点云3D环形投影失败")
            return np.eye(4), 0.0, {'error': 'source_3d_ring_failed'}

        print(f"    > 源点云3D环形结构: {len(source_ring_3d['points'])} 个3D点")
        debug_info['source_ring_3d'] = source_ring_3d

        # 步骤4: 在目标点云中构建对应的3D环形结构
        print("    > 步骤4: 在目标点云中构建环形结构...")
        target_ring_3d = matcher.extract_target_ring_3d(target_pcd_roi, source_ring_3d)

        if target_ring_3d['type'] == 'none':
            print("    ⚠️ 目标点云环形结构构建失败")
            return np.eye(4), 0.0, {'error': 'target_3d_ring_failed'}

        print(f"    > 目标点云3D环形结构: {len(target_ring_3d['points'])} 个3D点")
        debug_info['target_ring_3d'] = target_ring_3d

        # 步骤5: 3D环形结构匹配
        print("    > 步骤5: 3D环形结构匹配...")
        transform_matrix, confidence = matcher.match_3d_rings(source_ring_3d, target_ring_3d)
        
        print(f"    > 线性匹配完成: 置信度 {confidence:.4f}")
        debug_info['confidence'] = confidence

        # 保存3D环形结构调试可视化
        try:
            matcher._save_3d_rings_debug_info(
                source_pcd_roi, target_pcd_roi, source_ring_3d, target_ring_3d,
                transform_matrix, f"ring_match_conf_{confidence:.3f}"
            )
        except Exception as e:
            print(f"    [调试] 3D环形可视化保存失败，跳过: {e}")

        # 可视化（如果启用）
        if visualize:
            try:
                _visualize_ring_registration(source_pcd_roi, target_pcd_roi, source_ring_3d, target_ring_3d,
                                           transform_matrix, "改进的环形连接配准结果")
            except Exception as e:
                print(f"    [调试] 可视化失败，跳过: {e}")
        
        return transform_matrix, confidence, debug_info
        
    except Exception as e:
        print(f"    ❌ 改进线性配准流水线失败: {e}")
        import traceback
        traceback.print_exc()
        return np.eye(4), 0.0, {'error': str(e)}


def _visualize_ring_registration(source_pcd: o3d.geometry.PointCloud, target_pcd: o3d.geometry.PointCloud,
                               source_ring_3d: Dict[str, Any], target_ring_3d: Dict[str, Any],
                               transform: np.ndarray, title: str = "环形连接配准可视化"):
    """可视化环形连接配准结果"""
    try:
        geometries = []

        # 源点云（橙色）
        src_vis = o3d.geometry.PointCloud(source_pcd)
        src_vis.paint_uniform_color([1.0, 0.7, 0.0])
        geometries.append(src_vis)

        # 目标点云（蓝色）
        tgt_vis = o3d.geometry.PointCloud(target_pcd)
        tgt_vis.paint_uniform_color([0.0, 0.6, 0.9])
        geometries.append(tgt_vis)

        # 源环形结构（红色点）
        if source_ring_3d['type'] != 'none' and len(source_ring_3d['points']) >= 3:
            src_ring_pcd = o3d.geometry.PointCloud()
            src_ring_pcd.points = o3d.utility.Vector3dVector(source_ring_3d['points'])
            src_ring_pcd.paint_uniform_color([1.0, 0.0, 0.0])
            geometries.append(src_ring_pcd)

            # 创建源环形连接线
            ring_points = source_ring_3d['points']
            ring_lines = [[i, (i + 1) % len(ring_points)] for i in range(len(ring_points))]
            src_ring_lines = o3d.geometry.LineSet()
            src_ring_lines.points = o3d.utility.Vector3dVector(ring_points)
            src_ring_lines.lines = o3d.utility.Vector2iVector(ring_lines)
            src_ring_lines.paint_uniform_color([1.0, 0.0, 0.0])
            geometries.append(src_ring_lines)

        # 目标环形结构（绿色点）
        if target_ring_3d['type'] != 'none' and len(target_ring_3d['points']) >= 3:
            tgt_ring_pcd = o3d.geometry.PointCloud()
            tgt_ring_pcd.points = o3d.utility.Vector3dVector(target_ring_3d['points'])
            tgt_ring_pcd.paint_uniform_color([0.0, 1.0, 0.0])
            geometries.append(tgt_ring_pcd)

            # 创建目标环形连接线
            ring_points = target_ring_3d['points']
            ring_lines = [[i, (i + 1) % len(ring_points)] for i in range(len(ring_points))]
            tgt_ring_lines = o3d.geometry.LineSet()
            tgt_ring_lines.points = o3d.utility.Vector3dVector(ring_points)
            tgt_ring_lines.lines = o3d.utility.Vector2iVector(ring_lines)
            tgt_ring_lines.paint_uniform_color([0.0, 1.0, 0.0])
            geometries.append(tgt_ring_lines)

        # 变换后的源点云（紫色）
        src_transformed = o3d.geometry.PointCloud(source_pcd)
        src_transformed.transform(transform)
        src_transformed.paint_uniform_color([0.8, 0.0, 0.8])
        geometries.append(src_transformed)

        # 变换后的源环形结构（黄色）
        if source_ring_3d['type'] != 'none' and len(source_ring_3d['points']) >= 3:
            src_ring_transformed = o3d.geometry.PointCloud()
            src_ring_transformed.points = o3d.utility.Vector3dVector(source_ring_3d['points'])
            src_ring_transformed.transform(transform)
            src_ring_transformed.paint_uniform_color([1.0, 1.0, 0.0])
            geometries.append(src_ring_transformed)

        # 显示
        display_pcds(geometries, window_title=title)

    except Exception as e:
        print(f"    ⚠️ 环形配准可视化失败: {e}")


def _visualize_improved_registration(source_pcd: o3d.geometry.PointCloud, target_pcd: o3d.geometry.PointCloud,
                                   src_line_3d: Dict[str, Any], tgt_line_3d: Dict[str, Any],
                                   transform: np.ndarray, title: str = "改进线性配准可视化"):
    """可视化改进的线性配准结果"""
    try:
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
        print(f"    ⚠️ 改进线性配准可视化失败: {e}")


def create_improved_linear_registration_function():
    """
    创建改进的线性配准函数，用于替换原有的线性配准
    """
    def improved_linear_registration(yolo_model, source_image_path: str, target_pcd_roi: o3d.geometry.PointCloud,
                                   source_pcd_roi: o3d.geometry.PointCloud, camera_intrinsics: np.ndarray, 
                                   camera_extrinsics: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """
        改进的线性配准包装函数
        
        Returns:
            transform_matrix: 4x4变换矩阵
            confidence: 匹配置信度
        """
        transform, confidence, debug_info = improved_linear_registration_pipeline(
            yolo_model, source_image_path, target_pcd_roi, source_pcd_roi,
            camera_intrinsics, camera_extrinsics, visualize=False
        )
        
        return transform, confidence
    
    return improved_linear_registration
