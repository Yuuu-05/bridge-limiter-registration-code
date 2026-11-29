# src/core/verification.py
# -*- coding: utf-8 -*-
"""
3D→2D 投影验证：理论框 vs YOLO 检测框的 IoU
"""
from __future__ import annotations
import os
import time
import copy
from typing import List, Tuple
import numpy as np
import cv2
import open3d as o3d
from ultralytics import YOLO

# 相对/绝对导入兼容
try:
    from .. import config
    from ..utils.file_utils import find_png_in_same_dir
    from ..utils.geometry_utils import project_pcd_to_maps, pcd_to_shaded_image, project_boxes_to_2d
    from ..utils.visualization_utils import show_key_intermediate_images
except Exception:
    import config  # type: ignore
    from utils.file_utils import find_png_in_same_dir  # type: ignore
    from utils.geometry_utils import project_pcd_to_maps, pcd_to_shaded_image, project_boxes_to_2d  # type: ignore
    from utils.visualization_utils import show_key_intermediate_images  # type: ignore


# ---------- 工具函数 ---------- #
def _clip_box(box: Tuple[int, int, int, int], w: int, h: int) -> List[int]:
    """裁剪边界框到图像范围"""
    x1, y1, x2, y2 = box
    return [max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)]


def rotate_o3d_intrinsics_90cw(intr: o3d.camera.PinholeCameraIntrinsic) -> o3d.camera.PinholeCameraIntrinsic:
    """
    图像顺时针旋转90°时的内参同步变换。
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

    print(f"    [LOG][intr-rot90 CW] (w,h)=({w},{h}) -> (W',H')=({h},{w})")
    print(f"    [LOG][intr-rot90 CW] K:\n{K}\n    -> K_rot:\n{K_rot}")
    # 关键：返回 (h, w)
    return o3d.camera.PinholeCameraIntrinsic(int(h), int(w), K_rot)


def rotate_o3d_intrinsics_90ccw(intr: o3d.camera.PinholeCameraIntrinsic) -> o3d.camera.PinholeCameraIntrinsic:
    """
    图像逆时针旋转90°时的内参同步变换。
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

    print(f"    [LOG][intr-rot90 CCW] (w,h)=({w},{h}) -> (W',H')=({h},{w})")
    print(f"    [LOG][intr-rot90 CCW] K:\n{K}\n    -> K_rot:\n{K_rot}")
    # 关键：返回 (h, w)
    return o3d.camera.PinholeCameraIntrinsic(int(h), int(w), K_rot)

# ---------- YOLO 验证 ---------- #
def run_yolo_validation(yolo_model: YOLO,
                        image_to_check: np.ndarray,
                        predicted_boxes: List[Tuple[int, int, int, int]],
                        conf_thres: float = 0.25,
                        classes: List[int] | None = None) -> Tuple[float, np.ndarray]:
    """
    对单张图进行 YOLO 推理，并与理论框做 IoU 评估（简单最优匹配）。
    返回: (平均IoU, 可视化图)
    """
    # 日志：输入图像与参数
    if image_to_check is None:
        print("    [ERR][yolo-val] image_to_check is None")
    else:
        print(f"    [LOG][yolo-val] input image dtype={image_to_check.dtype}, shape={image_to_check.shape}")
    print(f"    [LOG][yolo-val] conf_thres={conf_thres}, classes={classes}, n_pred_boxes={len(predicted_boxes)}")

    # 保证是BGR三通道
    if len(image_to_check.shape) == 2 or (image_to_check.ndim == 3 and image_to_check.shape[2] == 1):
        print("    [LOG][yolo-val] input image is gray, convert to BGR")
        image_to_check = cv2.cvtColor(image_to_check, cv2.COLOR_GRAY2BGR)

    h, w = image_to_check.shape[:2]
    print(f"    [LOG][yolo-val] image size (w,h)=({w},{h})")

    # 裁剪理论框到图像范围并打印前若干个
    predicted_boxes = [_clip_box(b, w, h) for b in predicted_boxes]
    for i, b in enumerate(predicted_boxes[:5]):
        print(f"      [LOG][yolo-val] predicted_box[{i}]: {b}")
    if len(predicted_boxes) > 5:
        print(f"      [LOG][yolo-val] ... ({len(predicted_boxes)-5} more)")

    # YOLO 推理
    t0 = time.time()
    results = yolo_model.predict(source=image_to_check, verbose=False, conf=conf_thres, classes=classes)
    infer_time = time.time() - t0
    print(f"    [LOG][yolo-val] YOLO inference time = {infer_time:.4f}s")

    # 解析检测框
    r0 = results[0]
    vis_img = r0.plot()
    det_boxes = r0.boxes.xyxy.cpu().numpy().astype(int).tolist()
    det_boxes = [_clip_box(b, w, h) for b in det_boxes]

    print(f"    > YOLO 检测到 {len(det_boxes)} 个框，理论框 {len(predicted_boxes)} 个")
    for i, b in enumerate(det_boxes[:5]):
        print(f"      [LOG][yolo-val] det_box[{i}]: {b}")
    if len(det_boxes) > 5:
        print(f"      [LOG][yolo-val] ... ({len(det_boxes)-5} more)")

    if not predicted_boxes or not det_boxes:
        print("    ⚠️ 理论框或检测框为空，IoU=0")
        return 0.0, vis_img

    # 使用简单的最大IoU匹配策略（原始方法）
    def calculate_iou(box1, box2):
        """计算两个框的IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    # 简单贪心匹配：每个理论框找最大IoU的检测框
    total_iou = 0.0
    matched_count = 0
    used_det_indices = set()

    for k, pred_box in enumerate(predicted_boxes):
        best_iou = 0.0
        best_det_idx = -1

        for det_idx, det_box in enumerate(det_boxes):
            if det_idx in used_det_indices:
                continue

            iou = calculate_iou(pred_box, det_box)
            if iou > best_iou:
                best_iou = iou
                best_det_idx = det_idx

        print(f"      [LOG][yolo-val] pred[{k}] best_iou={best_iou:.4f} (det_idx={best_det_idx})")
        if best_iou > 0.0:
            total_iou += best_iou
            matched_count += 1
            if best_det_idx >= 0:
                used_det_indices.add(best_det_idx)

    # 平均IoU计算方式：总IoU除以理论框数量
    avg_iou = total_iou / len(predicted_boxes) if len(predicted_boxes) > 0 else 0.0
    print(f"    > 平均IoU={avg_iou:.4f}, 匹配数={matched_count}/{len(predicted_boxes)}")
    return avg_iou, vis_img


# ---------- 主流程：多模态验证（带详细调试日志） ---------- #
def verify_and_refine_pose(yolo_model: YOLO,
                           source_pcd: o3d.geometry.PointCloud,
                           target_pcd: o3d.geometry.PointCloud,
                           initial_transform: np.ndarray,
                           intrinsics: o3d.camera.PinholeCameraIntrinsic,
                           bounding_box_meshes,   # List[o3d.geometry.AxisAlignedBoundingBox 或 mesh]
                           current_ply_path: str,
                           iou_threshold: float,
                           voxel_size: float) -> Tuple[np.ndarray, str, float]:
    """
    通过比较 3D 投影与 YOLO 检测执行跨模态验证。
    关键修复：在源RGB图像上进行验证，而不是在阴影图上
    返回: (最终变换, 状态字符串, YOLO耗时)
    """

    def _np(arr):
        return np.array(arr, dtype=float)

    def adapt_intrinsics_to_image(intr: o3d.camera.PinholeCameraIntrinsic, img_w: int, img_h: int):
        # [FIX] 如果尺寸已匹配（或仅1像素内差异），直接返回，避免误缩放
        if abs(intr.width - img_w) <= 1 and abs(intr.height - img_h) <= 1:
            return intr
        """将标定内参按当前图像分辨率缩放（保持主点/焦距比例）"""
        K = intr.intrinsic_matrix.copy()
        sx = float(img_w) / float(intr.width) if intr.width > 0 else 1.0
        sy = float(img_h) / float(intr.height) if intr.height > 0 else 1.0
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] *= sx
        K[1, 2] *= sy
        new_intr = o3d.camera.PinholeCameraIntrinsic(int(img_w), int(img_h), K)
        return new_intr

    print("\n--- 步骤 5: 多模态交叉验证 (3D投影 vs 2D检测) ---")

    # 0) 记录配准矩阵基本信息
    detR = np.linalg.det(initial_transform[:3, :3])
    print(f"    [DEBUG] initial_transform det(R)={detR:.6f}, "
          f"T=[{initial_transform[0,3]:.4f}, {initial_transform[1,3]:.4f}, {initial_transform[2,3]:.4f}]")
    print(f"    [DEBUG] initial_transform:\n{initial_transform}")

    # 1) 获取源RGB图像
    png_path = find_png_in_same_dir(current_ply_path)
    print(f"    [DEBUG] PLY: {current_ply_path}")
    print(f"    [DEBUG] PNG: {png_path if png_path else 'None'}")
    if not png_path or not os.path.exists(png_path):
        print("    ❌ 错误: 多模态验证需要源RGB图像，但未找到对应图像文件")
        return initial_transform, "NO_IMAGE_FOR_VERIFICATION", 0.0

    img = cv2.imread(png_path)
    if img is None:
        print(f"    ❌ 错误: 无法读取图像文件 {png_path}")
        return initial_transform, "INVALID_IMAGE", 0.0
    H0, W0 = img.shape[:2]
    print(f"    [DEBUG] image.shape (HxW) = {H0} x {W0}")
    print(f"    [DEBUG] intrinsics(size)   = {intrinsics.width} x {intrinsics.height}")
    print(f"    [DEBUG] intrinsics(K):\n{intrinsics.intrinsic_matrix}")

    # 在尝试旋转之前先算好 T_source<-target
    T_source_target = np.linalg.inv(initial_transform)
    print("    > 应用配准变换投影包围盒（T_source<-target = inv(initial_transform)）...")
    print(f"    [DEBUG] det(R(inv))={np.linalg.det(T_source_target[:3,:3]):.6f}, "
          f"T(inv)=[{T_source_target[0,3]:.4f}, {T_source_target[1,3]:.4f}, {T_source_target[2,3]:.4f}]")
    print(f"    [DEBUG] inv(initial_transform):\n{T_source_target}")

    # 1.1) 处理竖版图像：CW 与 CCW 两个方向各尝试一次，取更优 IoU
    K_used = intrinsics
    rotated = False  # 仅在选择 CW 时用于 JSON 字段 rotated_90_cw
    if H0 > W0:
        # 尝试 CW
        img_cw = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        K_cw = rotate_o3d_intrinsics_90cw(intrinsics)
        if (img_cw.shape[1] != K_cw.width) or (img_cw.shape[0] != K_cw.height):
            K_cw = adapt_intrinsics_to_image(K_cw, img_cw.shape[1], img_cw.shape[0])
        boxes_cw = project_boxes_to_2d(bounding_box_meshes, T_source_target, K_cw)
        iou_cw, _ = run_yolo_validation(
            yolo_model, img_cw, boxes_cw,
            conf_thres=getattr(config, "YOLO_CONF_THRES", 0.25),
            classes=getattr(config, "YOLO_CLASSES", None)
        )

        # 尝试 CCW
        img_ccw = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        K_ccw = rotate_o3d_intrinsics_90ccw(intrinsics)
        if (img_ccw.shape[1] != K_ccw.width) or (img_ccw.shape[0] != K_ccw.height):
            K_ccw = adapt_intrinsics_to_image(K_ccw, img_ccw.shape[1], img_ccw.shape[0])
        boxes_ccw = project_boxes_to_2d(bounding_box_meshes, T_source_target, K_ccw)
        iou_ccw, _ = run_yolo_validation(
            yolo_model, img_ccw, boxes_ccw,
            conf_thres=getattr(config, "YOLO_CONF_THRES", 0.25),
            classes=getattr(config, "YOLO_CLASSES", None)
        )

        if iou_ccw > iou_cw:
            img, K_used, boxes_2d = img_ccw, K_ccw, boxes_ccw
            rotated = False  # JSON 字段“rotated_90_cw”为 False（实际是 CCW）
            print(f"    [INFO] 竖图双向尝试: IoU(CW)={iou_cw:.4f}, IoU(CCW)={iou_ccw:.4f} -> 选择 CCW")
        else:
            img, K_used, boxes_2d = img_cw, K_cw, boxes_cw
            rotated = True   # 只有选择 CW 才设置为 True
            print(f"    [INFO] 竖图双向尝试: IoU(CW)={iou_cw:.4f}, IoU(CCW)={iou_ccw:.4f} -> 选择 CW")
    else:
        # 横图直接使用
        boxes_2d = project_boxes_to_2d(bounding_box_meshes, T_source_target, K_used)

    H, W = img.shape[:2]
    # 1.2) 如分辨率与K不一致，按需做K缩放适配（默认开启，可通过 config.AUTO_ADAPT_INTRINSICS 关闭）
    need_scale = (W != K_used.width) or (H != K_used.height)
    print(f"    [DEBUG] image.size=({W},{H}), K.size=({K_used.width},{K_used.height}), need_scale={need_scale}")
    if need_scale:
        auto_adapt = getattr(config, "AUTO_ADAPT_INTRINSICS", True)
        if auto_adapt:
            print("    [INFO] image.size != K.size → 启用内参与图像尺寸自适配")
            K_used = adapt_intrinsics_to_image(K_used, W, H)
            print(f"    [DEBUG] K(adapted to image):\n{K_used.intrinsic_matrix}")
            # 适配后需重新投影一次（不改变逻辑，只确保一致）
            boxes_2d = project_boxes_to_2d(bounding_box_meshes, T_source_target, K_used)
        else:
            print("    [WARN] image.size != K.size 且未启用自动自适配，投影可能整体偏移/缩放")

    print(f"    > 使用源RGB图像进行验证: {os.path.basename(png_path)}")
    print(f"    > 图像尺寸(最终用于验证): {W}x{H}，K.size=({K_used.width},{K_used.height})")

    print(f"    > 投影得到 {len(boxes_2d)} 个2D理论框")
    inside_cnt, outside_cnt = 0, 0
    for i, (x1, y1, x2, y2) in enumerate(boxes_2d[:12]):
        w_box, h_box = (x2 - x1), (y2 - y1)
        inb = (x2 >= 0) and (y2 >= 0) and (x1 < W) and (y1 < H)
        if inb:
            inside_cnt += 1
        else:
            outside_cnt += 1
        print(f"      框{i+1}: [{x1}, {y1}, {x2}, {y2}] 大小:{w_box}x{h_box}  "
              f"{'IN' if inb else 'OUT'}-OF-IMAGE")
    if len(boxes_2d) > 12:
        print(f"      [LOG] ... ({len(boxes_2d)-12} more)")
    print(f"    [DEBUG] boxes in-bounds: {inside_cnt}, out-of-bounds: {outside_cnt}")

    if len(boxes_2d) == 0:
        print("    ❌ 警告: 无有效的2D投影框，可能是配准失败或包围盒不在视野内")
        return initial_transform, "NO_PROJECTED_BOXES", 0.0

    # 3) YOLO 检测与 IoU 验证
    print("    > 在源RGB图像上执行YOLO检测和IoU验证...")
    t0 = time.time()
    avg_iou, yolo_vis = run_yolo_validation(
        yolo_model, img, boxes_2d,
        conf_thres=getattr(config, "YOLO_CONF_THRES", 0.25),
        classes=getattr(config, "YOLO_CLASSES", None)
    )
    t_yolo = time.time() - t0
    print(f"    > YOLO验证完成，耗时: {t_yolo:.4f}秒")
    print(f"    [DEBUG] 平均IoU={avg_iou:.6f}  阈值={iou_threshold:.3f}")

    # 3.1) yolo_vis 兜底
    if yolo_vis is None or yolo_vis.size == 0:
        print("    [WARN] YOLO 可视化返回空，使用原图作为底图叠加可视化")
        yolo_vis = img.copy()

    # 4) 生成可视化图像并落盘
    try:
        from pathlib import Path
        outputs_dir = Path("outputs")
        outputs_dir.mkdir(exist_ok=True)

        vis = yolo_vis.copy()
        # 在YOLO检测结果上叠加理论投影框（绿色）
        for i, (x1, y1, x2, y2) in enumerate(boxes_2d):
            # 裁剪到图像边界，避免画框越界异常
            x1c, y1c = max(0, int(x1)), max(0, int(y1))
            x2c, y2c = min(W - 1, int(x2)), min(H - 1, int(y2))
            cv2.rectangle(vis, (x1c, y1c), (x2c, y2c), (0, 255, 0), 3, lineType=cv2.LINE_AA)
            cv2.putText(vis, f"Proj{i+1}", (x1c, max(0, y1c - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 添加结果文本与图例
        status_text = f"IoU: {avg_iou:.4f} => {'PASSED' if avg_iou >= iou_threshold else 'FAIL'}"
        text_color = (0, 255, 0) if avg_iou >= iou_threshold else (0, 0, 255)
        cv2.putText(vis, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 3)
        cv2.putText(vis, "Red: YOLO detections", (20, vis.shape[0]-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(vis, "Green: 3D projections", (20, vis.shape[0]-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        base_name = os.path.splitext(os.path.basename(current_ply_path))[0]
        save_path = outputs_dir / f"verification_{base_name}_IoU{avg_iou:.4f}.png"
        cv2.imwrite(str(save_path), vis)
        print(f"    > 验证结果图像已保存: {save_path}")

        # 额外：落一份简短的JSON用于复盘（不影响主流程）
        try:
            import json
            meta = {
                "ply": os.path.relpath(current_ply_path),
                "png": os.path.relpath(png_path),
                "image_size": [int(W), int(H)],
                # 沿用原字段：仅在选择 CW 时为 True；CCW 或未旋转为 False
                "rotated_90_cw": bool(rotated),
                "K_used": K_used.intrinsic_matrix.tolist(),
                "iou": float(avg_iou),
                "iou_threshold": float(iou_threshold),
                "num_proj_boxes": int(len(boxes_2d)),
                "detR_initial": float(detR),
            }
            json_path = outputs_dir / f"verification_{base_name}_IoU{avg_iou:.4f}.json"
            with open(json_path, "w") as f:
                json.dump(meta, f, indent=2)
            print(f"    > 验证元数据已保存: {json_path}")
        except Exception as je:
            print(f"    [WARN] 保存验证元数据失败: {je}")

    except Exception as e:
        print(f"    ⚠️ 保存验证图像失败: {e}")

    # 5) 最终判定
    if avg_iou >= iou_threshold:
        print(f"    ✅ 多模态验证通过! IoU({avg_iou:.4f}) >= 阈值({iou_threshold:.4f})")
        return initial_transform, f"VERIFIED_IOU_{avg_iou:.4f}", t_yolo
    else:
        print(f"    ❌ 多模态验证失败! IoU({avg_iou:.4f}) < 阈值({iou_threshold:.4f})")
        
        # 6) 启动增强救援配准算法
        print("\n--- 🚨 启动救援机制 ---")
        try:
            from .enhanced_rescue_registration import enhanced_rescue_registration_pipeline
            
            # 获取原始YOLO检测框和置信度
            from ..utils.yolo_utils import get_yolo_boxes_with_confidence
            source_yolo_boxes, source_confidences = get_yolo_boxes_with_confidence(
                yolo_model, png_path, conf_thres=getattr(config, "YOLO_CONF_THRES", 0.25)
            )
            
            # 需要从调用者获取完整的源点云
            # 这里先返回失败结果，让主流程调用救援算法
            print("    > 验证失败，需要在主流程中启动救援配准...")
            return initial_transform, f"RESCUE_NEEDED_IOU_{avg_iou:.4f}", t_yolo
            
        except Exception as rescue_error:
            print(f"    ❌ 救援机制初始化失败: {rescue_error}")
            return initial_transform, f"YOLO_FAILED_IOU_{avg_iou:.4f}", t_yolo
