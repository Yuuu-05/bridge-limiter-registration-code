# src/core/verification.py
# -*- coding: utf-8 -*-
"""
3D→2D 投影验证：理论框 vs YOLO 检测框的IoU
"""
from __future__ import annotations
import os
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
import open3d as o3d
from ultralytics import YOLO

# 相对/绝对导入兼容
try:
    from .. import config
    from ..utils.file_utils import find_png_in_same_dir
    from ..utils.geometry_utils import project_boxes_to_2d
    from ..utils.detector import get_global_detector, YoloDetector
except Exception:
    import config  # type: ignore
    from utils.file_utils import find_png_in_same_dir  # type: ignore
    from utils.geometry_utils import project_boxes_to_2d  # type: ignore
    from utils.detector import get_global_detector, YoloDetector  # type: ignore

def _adapt_intrinsics_to_image(intr: o3d.camera.PinholeCameraIntrinsic, img_w: int, img_h: int
) -> o3d.camera.PinholeCameraIntrinsic:
    """按图像尺寸线性缩放内参（若尺寸一致则直接返回）"""
    if abs(intr.width - img_w) <= 1 and abs(intr.height - img_h) <= 1:
        return intr
    K = np.array(intr.intrinsic_matrix, dtype=float)
    sx, sy = img_w / max(1, intr.width), img_h / max(1, intr.height)
    K[0,0] *= sx; K[1,1] *= sy; K[0,2] *= sx; K[1,2] *= sy
    return o3d.camera.PinholeCameraIntrinsic(int(img_w), int(img_h), K)

def _avg_iou(projected_boxes: List[Tuple[int, int, int, int]],
             detected_boxes: List[Tuple[int, int, int, int]]) -> float:
    """Calculate greedy average IoU without triggering YOLO inference."""
    if not projected_boxes or not detected_boxes:
        return 0.0

    def iou(box_a: Tuple[int, int, int, int],
            box_b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
        inter = iw * ih
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        if union <= 0:
            return 0.0
        return inter / union

    used_indices = set()
    total_iou = 0.0
    match_count = 0

    for proj_box in projected_boxes:
        best_iou = 0.0
        best_idx = -1
        for idx, det_box in enumerate(detected_boxes):
            if idx in used_indices:
                continue
            current_iou = iou(proj_box, det_box)
            if current_iou > best_iou:
                best_iou = current_iou
                best_idx = idx
        if best_idx >= 0:
            used_indices.add(best_idx)
            total_iou += best_iou
            match_count += 1

    return total_iou / match_count if match_count > 0 else 0.0

def verify_and_refine_pose(yolo_model,
                           source_pcd: o3d.geometry.PointCloud,
                           target_pcd: o3d.geometry.PointCloud,
                           initial_transform: np.ndarray,
                           intrinsics: o3d.camera.PinholeCameraIntrinsic,
                           bounding_box_meshes,
                           current_ply_path: str,
                           iou_threshold: float,
                           voxel_size: float,
                           detector: Optional[YoloDetector] = None,
                           detection: Optional[Dict[str, object]] = None,
                           simple_mode: bool = False):
    """
    Consume cached detections when available and avoid duplicate YOLO inference.
    Processing assumes incoming RGB frames are already landscape-aligned.
    """
    def log(msg: str) -> None:
        if not simple_mode:
            print(msg)

    log("\n--- 步骤 5: 多模态交叉验证 (统一YOLO入口) ---")

    png_path = find_png_in_same_dir(current_ply_path)
    if not png_path or not os.path.exists(png_path):
        log("    ⚠️ 未找到用于验证的RGB图像")
        return initial_transform, "NO_IMAGE_FOR_VERIFICATION", 0.0

    img = cv2.imread(png_path)
    if img is None:
        log("    ⚠️ 无法读取图像")
        return initial_transform, "INVALID_IMAGE", 0.0

    H0, W0 = img.shape[:2]
    detector = detector or get_global_detector()
    cfg = config

    if detection is None:
        detection = detector.detect(
            png_path,
            conf=float(getattr(cfg, "YOLO_CONF_THRES", 0.25)),
            classes=getattr(cfg, "YOLO_CLASSES", None),
        )

    yolo_boxes_orig = [tuple(map(int, box)) for box in detection.get("boxes", [])]
    img_work = img
    K_used = _adapt_intrinsics_to_image(intrinsics, W0, H0)
    log(f"    [CHK] verify frame: {W0}x{H0} -> (none) -> {W0}x{H0}")

    yolo_boxes_work = yolo_boxes_orig[:]

    T_source_target = np.linalg.inv(initial_transform)
    boxes_2d = project_boxes_to_2d(bounding_box_meshes, T_source_target, K_used)

    t0 = time.time()
    projected_boxes = [tuple(map(int, box)) for box in boxes_2d]
    avg_iou = _avg_iou(projected_boxes, yolo_boxes_work)
    t_yolo = time.time() - t0
    log(f"    > 验证IoU: 平均IoU={avg_iou:.4f}, 匹配耗时={t_yolo:.3f}s")

    try:
        vis = img_work.copy()
        for i, (x1, y1, x2, y2) in enumerate(projected_boxes):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(vis, f"Proj{i+1}", (max(0, x1), max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        for i, (x1, y1, x2, y2) in enumerate(yolo_boxes_work):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"YOLO{i+1}", (max(0, x1), min(vis.shape[0] - 5, y2 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        status_text = f"IoU: {avg_iou:.4f} => {'PASSED' if avg_iou >= iou_threshold else 'FAIL'}"
        cv2.putText(vis, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 255, 0) if avg_iou >= iou_threshold else (0, 0, 255), 3)

        base = os.path.splitext(os.path.basename(current_ply_path))[0]
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)

        if getattr(config, "SAVE_VERIFICATION_VIS", True):
            cv2.imwrite(
                str(out_dir / f"verification_{base}_IoU{avg_iou:.4f}.png"),
                vis,
            )

        if getattr(config, "SAVE_VERIFICATION_JSON", True):
            meta = {
                "png": os.path.relpath(png_path),
                "rotation_used": "none",
                "work_size": [int(W0), int(H0)],
                "K_used": K_used.intrinsic_matrix.tolist(),
                "iou": float(avg_iou),
                "iou_threshold": float(iou_threshold),
                "cache_boxes": len(yolo_boxes_work),
            }
            with open(
                out_dir / f"verification_{base}_IoU{avg_iou:.4f}.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        log(f"    ⚠️ 验证可视化保存失败: {exc}")

    status = f"VERIFIED_IOU_{avg_iou:.4f}" if avg_iou >= iou_threshold else f"YOLO_FAILED_IOU_{avg_iou:.4f}"
    return initial_transform, status, t_yolo
