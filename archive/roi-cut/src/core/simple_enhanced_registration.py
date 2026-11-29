"""
极简增强配准算法 - 最小化干预解决ROI数据不足问题

核心原则：
1. 只做最必要的干预
2. 优先使用原始算法
3. 最小化失败风险
"""

import numpy as np
import open3d as o3d
import copy
import time
from typing import Tuple

try:
    from .. import config
    from ..utils.frustum_roi_utils import enhanced_crop_pcd_by_yolo_boxes
    from .robust_registration_optimized import robust_registration_with_yolo_guidance_fast
except Exception:
    import config  # type: ignore
    try:
        from utils.frustum_roi_utils import enhanced_crop_pcd_by_yolo_boxes  # type: ignore
        from core.robust_registration_optimized import robust_registration_with_yolo_guidance_fast  # type: ignore
    except Exception:
        def enhanced_crop_pcd_by_yolo_boxes(*args, **kwargs): return None
        def robust_registration_with_yolo_guidance_fast(*args, **kwargs): return np.eye(4), 0.0


class SimpleEnhancedRegistration:
    """极简增强配准类"""
    
    def __init__(self, voxel_size: float = 0.05):
        self.voxel_size = voxel_size
        # 非常严格的阈值 - 只在极端情况下才干预
        self.critical_threshold = 25  # 少于25个点才认为有问题
        
    def is_roi_critically_insufficient(self, source_pcd: o3d.geometry.PointCloud, 
                                     target_pcd: o3d.geometry.PointCloud) -> bool:
        """检测ROI是否严重不足（只有在极端情况下才扩展）"""
        source_count = len(source_pcd.points)
        target_count = len(target_pcd.points)
        
        print(f"    [检测] 源点云: {source_count} 点, 目标点云: {target_count} 点")
        
        # 只有在极少点云时才认为需要扩展
        is_critical = (source_count < self.critical_points_threshold or 
                      target_count < self.critical_points_threshold)
        
        if is_critical:
            print(f"    ⚠️ 检测到ROI点云严重不足，尝试保守扩展")
        else:
            print(f"    ✅ ROI点云数量可接受，使用原始ROI")
            
        return is_critical
    
    def try_conservative_expansion(self, source_pcd_full: o3d.geometry.PointCloud,
                                 target_pcd_full: o3d.geometry.PointCloud,
                                 yolo_boxes: np.ndarray,
                                 original_source: o3d.geometry.PointCloud,
                                 original_target: o3d.geometry.PointCloud) -> Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, bool]:
        """尝试保守的ROI扩展"""
        print("    > 尝试保守的ROI扩展...")
        
        # 只尝试小幅扩展，避免引入太多噪声
        expansion_factors = [1.3, 1.6]  # 保守的扩展因子
        
        best_source, best_target = original_source, original_target
        best_score = len(original_source.points)
        expansion_success = False
        
        for factor in expansion_factors:
            print(f"    > 尝试扩展因子: {factor}")
            
            # 扩展YOLO检测框
            expanded_boxes = self._expand_yolo_boxes(yolo_boxes, factor)
            
            try:
                # 重新切割点云
                expanded_source = enhanced_crop_pcd_by_yolo_boxes(
                    source_pcd_full, expanded_boxes, 
                    config.CAMERA_INTRINSICS, config.CAMERA_EXTRINSICS,
                    method='frustum'
                )
                
                expanded_target = enhanced_crop_pcd_by_yolo_boxes(
                    target_pcd_full, expanded_boxes,
                    config.CAMERA_INTRINSICS, config.CAMERA_EXTRINSICS, 
                    method='frustum'
                )
                
                source_count = len(expanded_source.points)
                target_count = len(expanded_target.points)
                
                print(f"      扩展后点数: 源={source_count}, 目标={target_count}")
                
                # 检查扩展是否有效且不过多
                if (source_count >= self.min_points_threshold and 
                    target_count >= self.min_points_threshold and
                    source_count <= 1500 and target_count <= 1500):  # 避免过度扩展
                    
                    # 检查扩展是否真的改善了情况
                    improvement_ratio = source_count / max(len(original_source.points), 1)
                    if improvement_ratio >= 1.5 and improvement_ratio <= 5.0:  # 合理的改善范围
                        best_source, best_target = expanded_source, expanded_target
                        best_score = source_count
                        expansion_success = True
                        print(f"      ✅ 扩展成功，改善比例: {improvement_ratio:.1f}x")
                        break
                        
            except Exception as e:
                print(f"      扩展失败: {e}")
                continue
        
        print(f"    > 最终选择: 源={len(best_source.points)}, 目标={len(best_target.points)}")
        return best_source, best_target, expansion_success
    
    def _expand_yolo_boxes(self, yolo_boxes: np.ndarray, factor: float) -> np.ndarray:
        """扩展YOLO检测框"""
        expanded_boxes = yolo_boxes.copy()
        
        for i in range(len(expanded_boxes)):
            x1, y1, x2, y2 = expanded_boxes[i]
            w, h = x2 - x1, y2 - y1
            
            # 计算扩展量
            expand_w = w * (factor - 1) / 2
            expand_h = h * (factor - 1) / 2
            
            # 应用扩展
            expanded_boxes[i] = [
                max(0, x1 - expand_w),
                max(0, y1 - expand_h),
                x2 + expand_w,
                y2 + expand_h
            ]
        
        return expanded_boxes
    
    def evaluate_registration_quality(self, source_pcd: o3d.geometry.PointCloud,
                                    target_pcd: o3d.geometry.PointCloud,
                                    transform: np.ndarray) -> Tuple[float, float]:
        """简单的配准质量评估"""
        source_transformed = copy.deepcopy(source_pcd).transform(transform)
        
        evaluation = o3d.pipelines.registration.evaluate_registration(
            source_transformed, target_pcd, self.voxel_size * 2.0
        )
        
        return evaluation.fitness, evaluation.inlier_rmse
    
    def simple_enhanced_pipeline(self, 
                                source_pcd_full: o3d.geometry.PointCloud,
                                target_pcd_full: o3d.geometry.PointCloud,
                                source_pcd_roi: o3d.geometry.PointCloud,
                                target_pcd_roi: o3d.geometry.PointCloud,
                                yolo_boxes: np.ndarray,
                                camera_intrinsics: o3d.camera.PinholeCameraIntrinsic) -> Tuple[np.ndarray, float]:
        """简化的增强配准流水线"""
        print("\n--- 简化增强配准流水线 ---")
        start_time = time.time()
        
        # 步骤1：检测ROI是否严重不足
        roi_critically_insufficient = self.is_roi_critically_insufficient(source_pcd_roi, target_pcd_roi)
        
        # 步骤2：决定是否需要扩展
        if roi_critically_insufficient:
            # 尝试保守扩展
            source_work, target_work, expansion_success = self.try_conservative_expansion(
                source_pcd_full, target_pcd_full, yolo_boxes,
                source_pcd_roi, target_pcd_roi
            )
            
            if not expansion_success:
                print("    ⚠️ ROI扩展未成功，使用原始ROI")
                source_work, target_work = source_pcd_roi, target_pcd_roi
        else:
            # 直接使用原始ROI
            source_work, target_work = source_pcd_roi, target_pcd_roi
        
        # 步骤3：执行配准（使用已经验证的快速算法）
        print("    > 执行快速鲁棒配准...")
        try:
            transform, reg_time = robust_registration_with_yolo_guidance_fast(
                source_work, target_work, yolo_boxes, camera_intrinsics, self.voxel_size
            )
            
            # 评估配准质量
            fitness, rmse = self.evaluate_registration_quality(source_work, target_work, transform)
            
            print(f"    > 配准结果: fitness={fitness:.4f}, rmse={rmse:.4f}")
            
            # 质量检查：如果质量很差，回退到原始ROI重试
            if roi_critically_insufficient and (fitness < 0.1 or rmse > self.voxel_size * 5):
                print("    ⚠️ 扩展后配准质量较差，回退到原始ROI重试...")
                fallback_transform, fallback_time = robust_registration_with_yolo_guidance_fast(
                    source_pcd_roi, target_pcd_roi, yolo_boxes, camera_intrinsics, self.voxel_size
                )
                
                fallback_fitness, fallback_rmse = self.evaluate_registration_quality(
                    source_pcd_roi, target_pcd_roi, fallback_transform
                )
                
                print(f"    > 回退结果: fitness={fallback_fitness:.4f}, rmse={fallback_rmse:.4f}")
                
                # 选择更好的结果
                if fallback_fitness > fitness * 1.2:  # 回退结果显著更好
                    print("    ✅ 采用回退结果")
                    transform = fallback_transform
                    fitness, rmse = fallback_fitness, fallback_rmse
                else:
                    print("    ✅ 保持扩展结果")
                    
        except Exception as e:
            print(f"    ❌ 配准执行失败: {e}")
            # 完全回退到原始快速算法
            print("    > 完全回退到原始快速配准...")
            transform, reg_time = robust_registration_with_yolo_guidance_fast(
                source_pcd_roi, target_pcd_roi, yolo_boxes, camera_intrinsics, self.voxel_size
            )
        
        total_time = time.time() - start_time
        
        print(f"    ✅ 简化增强配准完成")
        print(f"    > 总耗时: {total_time:.2f}秒")
        
        return transform, total_time


def simple_enhanced_registration_with_yolo_guidance(
    source_pcd_full: o3d.geometry.PointCloud,
    target_pcd_full: o3d.geometry.PointCloud,
    source_pcd_roi: o3d.geometry.PointCloud,
    target_pcd_roi: o3d.geometry.PointCloud,
    yolo_boxes: np.ndarray,
    camera_intrinsics: o3d.camera.PinholeCameraIntrinsic,
    voxel_size: float
) -> Tuple[np.ndarray, float]:
    """简化的增强YOLO引导配准（对外接口）"""
    enhancer = SimpleEnhancedRegistration(voxel_size)
    return enhancer.simple_enhanced_pipeline(
        source_pcd_full, target_pcd_full, source_pcd_roi, target_pcd_roi,
        yolo_boxes, camera_intrinsics
    )
