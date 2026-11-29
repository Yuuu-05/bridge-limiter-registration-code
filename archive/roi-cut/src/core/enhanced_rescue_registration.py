# src/core/enhanced_rescue_registration.py
# -*- coding: utf-8 -*-
"""
增强救援配准算法 - 解决ROI点云不足导致的配准失败问题
当IoU验证失败时，启动多阶段救援策略
"""

import numpy as np
import open3d as o3d
import cv2
import time
import copy
from typing import List, Tuple, Optional, Dict
from pathlib import Path

try:
    from .. import config
    from ..utils.geometry_utils import crop_pcd_by_yolo_boxes
    from ..utils.frustum_roi_utils import enhanced_crop_pcd_by_yolo_boxes
    from ..utils.yolo_utils import get_yolo_boxes_with_confidence
    from ..core import registration
    from ..core.robust_registration_optimized import robust_registration_with_yolo_guidance_fast
    from ..utils.visualization_utils import visualize_registration_result
except ImportError:
    # 绝对导入方式
    import sys
    from pathlib import Path
    # 添加项目根目录到路径
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    from src import config
    from src.utils.geometry_utils import crop_pcd_by_yolo_boxes
    from src.utils.frustum_roi_utils import enhanced_crop_pcd_by_yolo_boxes
    from src.utils.yolo_utils import get_yolo_boxes_with_confidence
    from src.core import registration
    from src.core.robust_registration_optimized import robust_registration_with_yolo_guidance_fast
    from src.utils.visualization_utils import visualize_registration_result


class EnhancedRescueRegistration:
    """增强救援配准算法类"""
    
    def __init__(self, yolo_model, camera_intrinsics, camera_extrinsics):
        self.yolo_model = yolo_model
        self.camera_intrinsics = camera_intrinsics
        self.camera_extrinsics = camera_extrinsics
        
        # 救援策略参数
        self.expansion_factors = [1.5, 2.0, 2.5]  # ROI扩展因子
        self.min_confidence_scores = [0.3, 0.2, 0.1]  # YOLO置信度阈值降级
        self.voxel_sizes = [config.VOXEL_SIZE, config.VOXEL_SIZE * 0.8, config.VOXEL_SIZE * 1.2]  # 多尺度体素
        
    def expand_yolo_boxes(self, yolo_boxes: List, expansion_factor: float, 
                         image_width: int, image_height: int) -> List:
        """
        扩展YOLO检测框以获取更多上下文信息
        """
        expanded_boxes = []
        for box in yolo_boxes:
            x1, y1, x2, y2 = box
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            width, height = x2 - x1, y2 - y1
            
            # 按扩展因子放大
            new_width = width * expansion_factor
            new_height = height * expansion_factor
            
            # 计算新的边界框
            new_x1 = max(0, int(center_x - new_width / 2))
            new_y1 = max(0, int(center_y - new_height / 2))
            new_x2 = min(image_width, int(center_x + new_width / 2))
            new_y2 = min(image_height, int(center_y + new_height / 2))
            
            expanded_boxes.append([new_x1, new_y1, new_x2, new_y2])
            
        return expanded_boxes
    
    def get_geometric_constraints(self, source_pcd: o3d.geometry.PointCloud, 
                                target_pcd: o3d.geometry.PointCloud) -> Dict:
        """
        从点云中提取几何约束信息（限位器的圆形特征等）
        """
        constraints = {}
        
        # 计算点云的基本几何特征
        source_bounds = source_pcd.get_axis_aligned_bounding_box()
        target_bounds = target_pcd.get_axis_aligned_bounding_box()
        
        constraints['source_center'] = source_bounds.get_center()
        constraints['target_center'] = target_bounds.get_center()
        constraints['source_extent'] = source_bounds.get_extent()
        constraints['target_extent'] = target_bounds.get_extent()
        
        # 检测圆形特征（限位器通常是圆形的）
        try:
            # 将点云投影到XY平面进行圆形检测
            source_points_2d = np.asarray(source_pcd.points)[:, :2]
            target_points_2d = np.asarray(target_pcd.points)[:, :2]
            
            # 简单的圆形度评估（基于点云分布的方差）
            if len(source_points_2d) > 10:
                source_center_2d = np.mean(source_points_2d, axis=0)
                source_distances = np.linalg.norm(source_points_2d - source_center_2d, axis=1)
                constraints['source_circularity'] = 1.0 / (1.0 + np.std(source_distances))
            else:
                constraints['source_circularity'] = 0.0
                
            if len(target_points_2d) > 10:
                target_center_2d = np.mean(target_points_2d, axis=0)
                target_distances = np.linalg.norm(target_points_2d - target_center_2d, axis=1)
                constraints['target_circularity'] = 1.0 / (1.0 + np.std(target_distances))
            else:
                constraints['target_circularity'] = 0.0
                
        except Exception as e:
            print(f"    [WARN] 几何约束计算失败: {e}")
            constraints['source_circularity'] = 0.0
            constraints['target_circularity'] = 0.0
            
        return constraints
    
    def multi_candidate_registration(self, source_pcd: o3d.geometry.PointCloud,
                                   target_pcd: o3d.geometry.PointCloud,
                                   yolo_boxes, voxel_size: float) -> List[Tuple[np.ndarray, float]]:
        """
        生成多个配准候选结果并评估
        """
        candidates = []
        
        # 策略1: 标准配准
        try:
            transform1, _ = registration.registration(source_pcd, target_pcd, voxel_size)
            fitness1 = self.evaluate_registration_quality(source_pcd, target_pcd, transform1)
            candidates.append((transform1, fitness1))
            print(f"    > 候选1(标准配准): fitness={fitness1:.4f}")
        except Exception as e:
            print(f"    [WARN] 标准配准失败: {e}")
        
        # 策略2: 鲁棒配准（如果有YOLO框）
        if len(yolo_boxes) > 0:
            try:
                # 确保yolo_boxes是numpy数组格式
                yolo_boxes_array = np.array(yolo_boxes) if not isinstance(yolo_boxes, np.ndarray) else yolo_boxes
                transform2, _ = robust_registration_with_yolo_guidance_fast(
                    source_pcd, target_pcd, yolo_boxes_array, self.camera_intrinsics, voxel_size
                )
                fitness2 = self.evaluate_registration_quality(source_pcd, target_pcd, transform2)
                candidates.append((transform2, fitness2))
                print(f"    > 候选2(鲁棒配准): fitness={fitness2:.4f}")
            except Exception as e:
                print(f"    [WARN] 鲁棒配准失败: {e}")
        
        # 策略3: 基于几何约束的配准
        try:
            transform3 = self.geometric_constrained_registration(source_pcd, target_pcd, voxel_size)
            fitness3 = self.evaluate_registration_quality(source_pcd, target_pcd, transform3)
            candidates.append((transform3, fitness3))
            print(f"    > 候选3(几何约束): fitness={fitness3:.4f}")
        except Exception as e:
            print(f"    [WARN] 几何约束配准失败: {e}")
        
        # 按fitness排序
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates
    
    def geometric_constrained_registration(self, source_pcd: o3d.geometry.PointCloud,
                                         target_pcd: o3d.geometry.PointCloud,
                                         voxel_size: float) -> np.ndarray:
        """
        基于几何约束的配准（利用限位器的圆形特征）
        """
        # 获取几何约束
        constraints = self.get_geometric_constraints(source_pcd, target_pcd)
        
        # 基于重心对齐的初始变换
        source_center = constraints['source_center']
        target_center = constraints['target_center']
        
        initial_transform = np.eye(4)
        initial_transform[:3, 3] = target_center - source_center
        
        # 应用初始变换
        source_temp = copy.deepcopy(source_pcd)
        source_temp.transform(initial_transform)
        
        # 执行ICP精细配准
        reg_p2p = o3d.pipelines.registration.registration_icp(
            source_temp, target_pcd, voxel_size * 2,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
        )
        
        # 组合变换
        final_transform = reg_p2p.transformation @ initial_transform
        return final_transform
    
    def evaluate_registration_quality(self, source_pcd: o3d.geometry.PointCloud,
                                    target_pcd: o3d.geometry.PointCloud,
                                    transform: np.ndarray) -> float:
        """
        评估配准质量
        """
        try:
            source_temp = copy.deepcopy(source_pcd)
            source_temp.transform(transform)
            
            # 使用ICP评估来计算fitness
            evaluation = o3d.pipelines.registration.evaluate_registration(
                source_temp, target_pcd, config.VOXEL_SIZE * 2, transform=np.eye(4)
            )
            
            return evaluation.fitness
        except Exception:
            return 0.0
    
    def rescue_registration_pipeline(self, source_pcd_full: o3d.geometry.PointCloud,
                                   target_pcd_cropped: o3d.geometry.PointCloud,
                                   yolo_boxes: List, confidence_scores: List,
                                   source_png_path: str, failed_transform: np.ndarray) -> Tuple[np.ndarray, str, float]:
        """
        救援配准主流程
        """
        print("\n--- 🚀 启动增强救援配准算法 ---")
        start_time = time.time()
        
        best_transform = failed_transform
        best_fitness = 0.0
        best_strategy = "ORIGINAL_FAILED"
        
        # 获取图像尺寸（用于边界框扩展）
        try:
            img = cv2.imread(source_png_path)
            img_height, img_width = img.shape[:2]
        except Exception:
            img_width, img_height = 1440, 1080  # 默认尺寸
        
        # 救援策略1: 扩展ROI区域
        print("  📡 策略1: 扩展ROI搜索区域")
        for i, expansion_factor in enumerate(self.expansion_factors):
            try:
                expanded_boxes = self.expand_yolo_boxes(yolo_boxes, expansion_factor, img_width, img_height)
                expanded_source_pcd = enhanced_crop_pcd_by_yolo_boxes(
                    source_pcd_full, np.array(expanded_boxes), self.camera_intrinsics, self.camera_extrinsics, method='frustum'
                )
                
                if len(expanded_source_pcd.points) < config.MIN_ROI_POINTS:
                    print(f"    > 扩展{expansion_factor}x后仍点数不足({len(expanded_source_pcd.points)})，跳过")
                    continue
                
                print(f"    > 扩展{expansion_factor}x: {len(expanded_source_pcd.points)} 点")
                
                # 多候选配准
                candidates = self.multi_candidate_registration(
                    expanded_source_pcd, target_pcd_cropped, expanded_boxes, self.voxel_sizes[i]
                )
                
                for j, (transform, fitness) in enumerate(candidates):
                    if fitness > best_fitness:
                        best_fitness = fitness
                        best_transform = transform
                        best_strategy = f"EXPANDED_ROI_{expansion_factor}x_CANDIDATE_{j+1}"
                        print(f"    ✅ 新最佳结果: {best_strategy}, fitness={fitness:.4f}")
                        
            except Exception as e:
                print(f"    ❌ 扩展ROI策略{i+1}失败: {e}")
        
        # 救援策略2: 降低YOLO置信度阈值，获取更多候选区域
        print("  🔍 策略2: 降低检测置信度阈值")
        for i, min_conf in enumerate(self.min_confidence_scores):
            try:
                # 重新检测，使用更低的置信度
                low_conf_boxes, low_conf_scores = get_yolo_boxes_with_confidence(
                    self.yolo_model, source_png_path, conf_thres=min_conf
                )
                
                if len(low_conf_boxes) <= len(yolo_boxes):
                    print(f"    > 置信度{min_conf}未产生新检测框，跳过")
                    continue
                
                print(f"    > 置信度{min_conf}: {len(low_conf_boxes)} 个检测框 (原{len(yolo_boxes)}个)")
                
                # 使用新的检测框进行ROI切割
                low_conf_source_pcd = enhanced_crop_pcd_by_yolo_boxes(
                    source_pcd_full, np.array(low_conf_boxes), self.camera_intrinsics, self.camera_extrinsics, method='frustum'
                )
                
                if len(low_conf_source_pcd.points) < config.MIN_ROI_POINTS:
                    continue
                
                # 多候选配准
                candidates = self.multi_candidate_registration(
                    low_conf_source_pcd, target_pcd_cropped, low_conf_boxes.tolist() if isinstance(low_conf_boxes, np.ndarray) else low_conf_boxes, self.voxel_sizes[i]
                )
                
                for j, (transform, fitness) in enumerate(candidates):
                    if fitness > best_fitness:
                        best_fitness = fitness
                        best_transform = transform
                        best_strategy = f"LOW_CONF_{min_conf}_CANDIDATE_{j+1}"
                        print(f"    ✅ 新最佳结果: {best_strategy}, fitness={fitness:.4f}")
                        
            except Exception as e:
                print(f"    ❌ 降低置信度策略{i+1}失败: {e}")
        
        # 救援策略3: 全局搜索（无ROI约束）
        print("  🌐 策略3: 全局搜索配准")
        try:
            # 对原始点云进行下采样以提高效率
            source_downsampled = source_pcd_full.voxel_down_sample(config.VOXEL_SIZE * 2)
            
            if len(source_downsampled.points) > 1000:  # 避免点云过大
                print(f"    > 全局搜索: {len(source_downsampled.points)} 点")
                
                # 多候选配准（无YOLO约束）
                candidates = self.multi_candidate_registration(
                    source_downsampled, target_pcd_cropped, [], config.VOXEL_SIZE * 1.5
                )
                
                for j, (transform, fitness) in enumerate(candidates):
                    if fitness > best_fitness:
                        best_fitness = fitness
                        best_transform = transform
                        best_strategy = f"GLOBAL_SEARCH_CANDIDATE_{j+1}"
                        print(f"    ✅ 新最佳结果: {best_strategy}, fitness={fitness:.4f}")
            else:
                print("    > 全局搜索: 下采样后点云过少，跳过")
                
        except Exception as e:
            print(f"    ❌ 全局搜索策略失败: {e}")
        
        # 总结救援结果
        rescue_time = time.time() - start_time
        print(f"\n--- 救援配准完成 ---")
        print(f"  最佳策略: {best_strategy}")
        print(f"  最佳适应度: {best_fitness:.4f}")
        print(f"  救援耗时: {rescue_time:.4f}秒")
        
        # 检查是否有改进
        original_fitness = self.evaluate_registration_quality(
            enhanced_crop_pcd_by_yolo_boxes(source_pcd_full, np.array(yolo_boxes), self.camera_intrinsics, self.camera_extrinsics, method='frustum'),
            target_pcd_cropped, failed_transform
        )
        
        if best_fitness > original_fitness * 1.1:  # 至少提升10%才认为有效
            print(f"  ✅ 救援成功！fitness提升: {original_fitness:.4f} -> {best_fitness:.4f}")
            return best_transform, f"RESCUE_SUCCESS_{best_strategy}", rescue_time
        else:
            print(f"  ❌ 救援未显著改善配准质量")
            return failed_transform, f"RESCUE_NO_IMPROVEMENT_{best_strategy}", rescue_time


def enhanced_rescue_registration_pipeline(yolo_model, source_pcd_full: o3d.geometry.PointCloud,
                                        target_pcd_cropped: o3d.geometry.PointCloud,
                                        yolo_boxes: List, confidence_scores: List,
                                        source_png_path: str, failed_transform: np.ndarray,
                                        camera_intrinsics, camera_extrinsics) -> Tuple[np.ndarray, str, float]:
    """
    增强救援配准的便捷入口函数
    """
    rescue_engine = EnhancedRescueRegistration(yolo_model, camera_intrinsics, camera_extrinsics)
    return rescue_engine.rescue_registration_pipeline(
        source_pcd_full, target_pcd_cropped, yolo_boxes, confidence_scores, 
        source_png_path, failed_transform
    )
