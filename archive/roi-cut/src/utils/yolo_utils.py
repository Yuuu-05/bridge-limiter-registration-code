import cv2
import numpy as np
from typing import Tuple

def get_yolo_boxes(yolo_model, image_path, conf_thres=0.25, classes=None):
    """
    使用YOLO模型对图像进行检测，返回边界框坐标。
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"    ⚠️ 无法读取图像: {image_path}")
            return np.empty((0, 4), dtype=int)

        h, w = image.shape[:2]
        if h > w:  # 竖图
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

        if len(image.shape) == 2 or image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        results = yolo_model.predict(source=image, verbose=False, conf=conf_thres, classes=classes)
        if not results:
            return np.empty((0, 4), dtype=int)

        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        return boxes

    except Exception as e:
        print(f"    ❌ YOLO推理错误: {e}")
        return np.empty((0, 4), dtype=int)


def get_yolo_boxes_with_confidence(yolo_model, image_path, conf_thres=0.25, classes=None) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用YOLO模型对图像进行检测，返回边界框坐标和置信度分数。
    
    Args:
        yolo_model: YOLO模型实例
        image_path: 图像路径
        conf_thres: 置信度阈值
        classes: 目标类别列表
        
    Returns:
        boxes: (N, 4) 边界框坐组 [x1, y1, x2, y2]
        confidences: (N,) 置信度分数
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"    ⚠️ 无法读取图像: {image_path}")
            return np.empty((0, 4), dtype=int), np.empty((0,), dtype=float)

        h, w = image.shape[:2]
        if h > w:  # 竖图
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

        if len(image.shape) == 2 or image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        results = yolo_model.predict(source=image, verbose=False, conf=conf_thres, classes=classes)
        if not results or not hasattr(results[0], 'boxes') or results[0].boxes is None:
            return np.empty((0, 4), dtype=int), np.empty((0,), dtype=float)

        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy().astype(float)
        
        return boxes, confidences

    except Exception as e:
        print(f"    ❌ YOLO推理错误: {e}")
        return np.empty((0, 4), dtype=int), np.empty((0,), dtype=float)
