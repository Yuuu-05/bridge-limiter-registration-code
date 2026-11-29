# src/utils/image_orientation_utils.py
# -*- coding: utf-8 -*-
"""
图像方向检测和校正工具
用于处理竖向图像的自动检测和坐标转换
"""
import cv2
import numpy as np
from typing import Tuple, List, Optional
import open3d as o3d


def detect_image_orientation(image: np.ndarray) -> str:
    """
    检测图像方向
    
    Args:
        image: 输入图像
        
    Returns:
        str: 'portrait' | 'landscape'
    """
    h, w = image.shape[:2]
    return 'portrait' if h > w else 'landscape'


def auto_rotate_image_for_yolo(image: np.ndarray) -> Tuple[np.ndarray, bool, str]:
    """
    自动旋转竖向图像为横向，以适配YOLO模型
    
    Args:
        image: 输入图像
        
    Returns:
        rotated_image: 旋转后的图像
        was_rotated: 是否进行了旋转
        rotation_type: 旋转类型 ('none', 'cw_90', 'ccw_90')
    """
    h, w = image.shape[:2]
    
    if h <= w:
        # 已经是横向图像，无需旋转
        return image, False, 'none'
    
    # 竖向图像，默认顺时针旋转90度
    rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return rotated_image, True, 'cw_90'


def convert_bbox_coordinates_after_rotation(boxes: List[Tuple[int, int, int, int]], 
                                           original_width: int, 
                                           original_height: int,
                                           rotation_type: str) -> List[Tuple[int, int, int, int]]:
    """
    将旋转后图像上的边界框坐标转换回原始图像坐标系
    
    Args:
        boxes: 旋转后图像上的边界框列表 [(x1, y1, x2, y2), ...]
        original_width: 原始图像宽度
        original_height: 原始图像高度  
        rotation_type: 旋转类型 ('none', 'cw_90', 'ccw_90')
        
    Returns:
        转换后的边界框列表
    """
    if rotation_type == 'none':
        return boxes
    
    converted_boxes = []
    
    for x1, y1, x2, y2 in boxes:
        if rotation_type == 'cw_90':
            # 顺时针90度旋转的逆变换（逆时针90度）
            # 旋转后图像尺寸为 (original_height, original_width)
            # 逆变换公式: (x', y') -> (y', original_height - 1 - x')
            new_x1 = y1
            new_y1 = original_height - 1 - x2
            new_x2 = y2  
            new_y2 = original_height - 1 - x1
            
            # 确保坐标顺序正确 (min, max)
            new_x1, new_x2 = min(new_x1, new_x2), max(new_x1, new_x2)
            new_y1, new_y2 = min(new_y1, new_y2), max(new_y1, new_y2)
            
        elif rotation_type == 'ccw_90':
            # 逆时针90度旋转的逆变换（顺时针90度）
            # 逆变换公式: (x', y') -> (original_width - 1 - y', x')
            new_x1 = original_width - 1 - y2
            new_y1 = x1
            new_x2 = original_width - 1 - y1
            new_y2 = x2
            
            # 确保坐标顺序正确
            new_x1, new_x2 = min(new_x1, new_x2), max(new_x1, new_x2)
            new_y1, new_y2 = min(new_y1, new_y2), max(new_y1, new_y2)
        else:
            new_x1, new_y1, new_x2, new_y2 = x1, y1, x2, y2
            
        converted_boxes.append((int(new_x1), int(new_y1), int(new_x2), int(new_y2)))
    
    return converted_boxes


def rotate_o3d_intrinsics_90cw(intr: o3d.camera.PinholeCameraIntrinsic) -> o3d.camera.PinholeCameraIntrinsic:
    """
    图像顺时针旋转90°时的内参同步变换
    旋转后图像尺寸 (W', H') = (h, w)
    """
    K = intr.intrinsic_matrix
    w, h = intr.width, intr.height
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    K_rot = np.zeros_like(K)
    K_rot[0, 0] = fy
    K_rot[1, 1] = fx
    K_rot[0, 2] = cy
    K_rot[1, 2] = (w - 1) - cx
    K_rot[2, 2] = 1.0

    return o3d.camera.PinholeCameraIntrinsic(int(h), int(w), K_rot)


def rotate_o3d_intrinsics_90ccw(intr: o3d.camera.PinholeCameraIntrinsic) -> o3d.camera.PinholeCameraIntrinsic:
    """
    图像逆时针旋转90°时的内参同步变换
    旋转后图像尺寸 (W', H') = (h, w)
    """
    K = intr.intrinsic_matrix
    w, h = intr.width, intr.height
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    K_rot = np.zeros_like(K)
    K_rot[0, 0] = fy
    K_rot[1, 1] = fx
    K_rot[0, 2] = (h - 1) - cy
    K_rot[1, 2] = cx
    K_rot[2, 2] = 1.0

    return o3d.camera.PinholeCameraIntrinsic(int(h), int(w), K_rot)


def smart_yolo_detection_with_rotation(yolo_model, 
                                     image_path: str, 
                                     conf_thres: float = 0.25, 
                                     classes: Optional[List[int]] = None,
                                     try_both_rotations: bool = True) -> Tuple[List[Tuple[int, int, int, int]], List[float], str]:
    """
    智能YOLO检测，自动处理图像方向问题
    
    Args:
        yolo_model: YOLO模型
        image_path: 图像路径
        conf_thres: 置信度阈值
        classes: 目标类别
        try_both_rotations: 对于竖图是否尝试两个旋转方向
        
    Returns:
        boxes: 检测到的边界框（原始图像坐标系）
        confidences: 置信度分数
        best_rotation: 使用的最佳旋转方式
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ 无法读取图像: {image_path}")
        return [], [], 'none'
    
    original_h, original_w = image.shape[:2]
    
    # 确保是BGR三通道
    if len(image.shape) == 2 or image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    orientation = detect_image_orientation(image)
    print(f"检测到图像方向: {orientation} ({original_w}x{original_h})")
    
    if orientation == 'landscape':
        # 横向图像，直接检测
        try:
            results = yolo_model.predict(source=image, verbose=False, conf=conf_thres, classes=classes)
            if not results or not hasattr(results[0], 'boxes') or results[0].boxes is None:
                return [], [], 'none'
            
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int).tolist()
            confidences = results[0].boxes.conf.cpu().numpy().tolist()
            return boxes, confidences, 'none'
        except Exception as e:
            print(f"❌ YOLO推理错误: {e}")
            return [], [], 'none'
    
    else:
        # 竖向图像，需要旋转处理
        best_boxes = []
        best_confidences = []
        best_rotation = 'cw_90'
        best_score = 0.0
        
        rotations_to_try = [('cw_90', cv2.ROTATE_90_CLOCKWISE)]
        if try_both_rotations:
            rotations_to_try.append(('ccw_90', cv2.ROTATE_90_COUNTERCLOCKWISE))
        
        for rotation_name, rotation_flag in rotations_to_try:
            try:
                # 旋转图像
                rotated_image = cv2.rotate(image, rotation_flag)
                
                # YOLO检测
                results = yolo_model.predict(source=rotated_image, verbose=False, conf=conf_thres, classes=classes)
                if not results or not hasattr(results[0], 'boxes') or results[0].boxes is None:
                    continue
                
                # 获取旋转后图像上的检测结果
                rotated_boxes = results[0].boxes.xyxy.cpu().numpy().astype(int).tolist()
                confidences = results[0].boxes.conf.cpu().numpy().tolist()
                
                # 转换回原始图像坐标系
                original_boxes = convert_bbox_coordinates_after_rotation(
                    rotated_boxes, original_w, original_h, rotation_name
                )
                
                # 计算检测质量分数（检测数量 × 平均置信度）
                if confidences:
                    score = len(confidences) * np.mean(confidences)
                    print(f"旋转方式 {rotation_name}: 检测到 {len(confidences)} 个目标, 平均置信度: {np.mean(confidences):.3f}, 分数: {score:.3f}")
                    
                    if score > best_score:
                        best_score = score
                        best_boxes = original_boxes
                        best_confidences = confidences
                        best_rotation = rotation_name
                else:
                    print(f"旋转方式 {rotation_name}: 未检测到任何目标")
                    
            except Exception as e:
                print(f"❌ 旋转方式 {rotation_name} 处理失败: {e}")
                continue
        
        print(f"选择最佳旋转方式: {best_rotation}, 最终检测到 {len(best_boxes)} 个目标")
        return best_boxes, best_confidences, best_rotation
