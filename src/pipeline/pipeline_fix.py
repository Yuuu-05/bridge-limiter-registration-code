# -*- coding: utf-8 -*-
"""
修复版pipeline - 解决限位器局部原点偏移问题
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, cast

import numpy as np
import open3d as o3d

# 使用修复版配置
try:
    from .. import config_fix as config
    # 导入修复版配置的所有参数
    LOCAL_ORIGIN_OFFSET = getattr(config, 'LOCAL_ORIGIN_OFFSET', np.array([0.0, 0.0, 0.114]))
    ENABLE_LOCAL_ORIGIN_COMPENSATION = getattr(config, 'ENABLE_LOCAL_ORIGIN_COMPENSATION', True)
    DEBUG_ORIGIN_OFFSET = getattr(config, 'DEBUG_ORIGIN_OFFSET', True)
    print(f"🔧 使用修复版配置，偏移补偿: {LOCAL_ORIGIN_OFFSET}")
except ImportError:
    from .. import config
    # 如果config_fix不可用，设置默认偏移值
    LOCAL_ORIGIN_OFFSET = np.array([0.0, 0.0, 0.114])  # Z轴+11.4cm 
    ENABLE_LOCAL_ORIGIN_COMPENSATION = True
    DEBUG_ORIGIN_OFFSET = True
    print("⚠️ 未找到config_fix，使用默认偏移补偿")

from ..core import verification
from ..core.robust_registration_optimized import (
    robust_registration_with_yolo_guidance_fast,
)
from ..utils.detector import YoloDetector, get_global_detector
from ..utils.file_utils import find_png_in_same_dir, read_point_cloud
from ..utils.frustum_roi_utils import enhanced_crop_pcd_by_yolo_boxes
from ..utils.geometry_utils import get_target_pcd_in_roi
from ..utils.visualization_utils import display_pcds
from ..utils.timer import PipelineTimer
from .session import TargetIndex, build_target_index


@dataclass
class Session:
    detector: YoloDetector
    target_pcd_full: o3d.geometry.PointCloud
    target_pcd_cropped: o3d.geometry.PointCloud
    bbox_meshes: List[o3d.geometry.TriangleMesh]
    target_index: TargetIndex


@dataclass
class Result:
    file: str
    transform: np.ndarray
    status: str
    time_registration: float
    time_inference: float
    time_verification: float
    fitness: float
    rmse: float
    iou: float
    detections: int


def _build_bbox_meshes_fixed() -> List[o3d.geometry.TriangleMesh]:
    """
    修复版本的包围盒网格构建函数
    - 添加局部原点偏移补偿
    - 解决 relative_matrix 语义定义不一致问题
    """
    bbox_file = getattr(config, 'BBOX_POSE_FILE', 'models/CAD_bounding_boxes.json')
    with open(bbox_file, "r", encoding="utf-8") as f:
        bboxes_data = json.load(f)

    meshes: List[o3d.geometry.TriangleMesh] = []
    
    # 获取局部原点偏移配置（直接使用模块级变量）
    enable_compensation = ENABLE_LOCAL_ORIGIN_COMPENSATION
    local_offset = LOCAL_ORIGIN_OFFSET
    debug_offset = DEBUG_ORIGIN_OFFSET
    
    if enable_compensation and debug_offset:
        print(f"\n🔧 [BBOX_FIX] 应用局部原点偏移补偿: {local_offset}")
        print(f"📝 [BBOX_FIX] 补偿原理：")
        print(f"   - 原始假设：relative_matrix平移向量 = 限位器几何中心位置")
        print(f"   - 实际情况：relative_matrix平移向量 = 限位器特征点位置")
        print(f"   - 补偿公式：mesh.translate(-dims/2.0 + local_offset)")
        print(f"   - 效果：将特征点定义转换为几何中心定义\n")
    
    for i, (bbox_name, bbox_info) in enumerate(bboxes_data.items(), 1):
        relative_matrix = np.array(bbox_info["relative_matrix"], dtype=float)
        dims = np.array(bbox_info["dimensions"], dtype=float)

        # 创建基础立方体
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=dims[0], height=dims[1], depth=dims[2]
        )
        
        # 【关键修复】应用局部原点偏移补偿
        if enable_compensation:
            # 新公式：将立方体中心移到原点，然后补偿局部原点偏移
            mesh.translate(-dims / 2.0 + local_offset)
            
            if debug_offset:
                center_before = -dims / 2.0
                center_after = -dims / 2.0 + local_offset
                world_pos = relative_matrix[:3, 3]
                print(f"🔧 [BBOX_{i:02d}] {bbox_name}")
                print(f"   dims: {dims}")
                print(f"   局部中心: {center_before} -> {center_after}")
                print(f"   world位置: {world_pos}")
                print(f"   net补偿: {local_offset}")
        else:
            # 原始代码：仅将几何中心移到原点
            mesh.translate(-dims / 2.0)
            
            if debug_offset:
                print(f"⚠️ [BBOX_{i:02d}] {bbox_name} (未补偿)")
        
        # 应用世界变换
        mesh.transform(relative_matrix)
        mesh.paint_uniform_color([0.0, 1.0, 0.0])
        meshes.append(mesh)
    
    if enable_compensation and debug_offset:
        print(f"✅ [BBOX_FIX] 完成 {len(meshes)} 个包围盒的偏移补偿\n")
    elif debug_offset:
        print(f"⚠️ [BBOX_FIX] 未启用偏移补偿，使用原始逻辑\n")
        
    return meshes


def build_session() -> Session:
    simple_mode = bool(getattr(config, "SIMPLE_LOG_OUTPUT", False))

    def log(msg: str) -> None:
        if not simple_mode:
            print(msg)

    log("    > Loading global YOLO detector...")
    detector = get_global_detector()

    target_file = getattr(config, 'TARGET_MODEL_FILE', 'data/斜T梁CAD.ply')
    log(f"    > Loading target point cloud: {target_file}")
    target_pcd_full = read_point_cloud(str(target_file))
    if not target_pcd_full.has_points():
        raise RuntimeError(
            f"Target point cloud '{target_file}' contains no points."
        )
    log(f"      Loaded target cloud with {len(target_pcd_full.points)} points.")

    bbox_file = getattr(config, 'BBOX_POSE_FILE', 'models/CAD_bounding_boxes.json')
    log("    > Cropping target point cloud with ROI definition...")
    target_pcd_cropped = get_target_pcd_in_roi(
        target_pcd_full, str(bbox_file)
    )
    log(
        f"      Cropped target cloud retains {len(target_pcd_cropped.points)} points."
    )

    log("    > Building ROI meshes with offset compensation...")
    bbox_meshes = _build_bbox_meshes_fixed()  # 使用修复版本
    log(f"      Prepared {len(bbox_meshes)} ROI meshes.")

    voxel_size = getattr(config, 'VOXEL_SIZE', 0.05)
    log("    > Building reusable target index...")
    target_index = build_target_index(target_pcd_cropped, voxel_size)

    return Session(
        detector=detector,
        target_pcd_full=target_pcd_full,
        target_pcd_cropped=target_pcd_cropped,
        bbox_meshes=bbox_meshes,
        target_index=target_index,
    )


def _empty_result(
    file_path: str,
    status: str,
    *,
    detections: int = 0,
    time_registration: float = 0.0,
    time_inference: float = 0.0,
    time_verification: float = 0.0,
) -> Result:
    return Result(
        file=file_path,
        transform=np.eye(4, dtype=float),
        status=status,
        time_registration=time_registration,
        time_inference=time_inference,
        time_verification=time_verification,
        fitness=0.0,
        rmse=0.0,
        iou=0.0,
        detections=detections,
    )


def _parse_iou(status: str) -> float:
    if "IOU_" not in status:
        return 0.0
    try:
        return float(status.split("_")[-1])
    except (ValueError, IndexError):
        return 0.0


def process_one(ply_path: str, session: Session) -> Result:
    """处理单个点云文件的配准验证（使用修复版本）"""
    ply_path = str(ply_path)
    simple_mode = bool(getattr(config, "SIMPLE_LOG_OUTPUT", False))

    def log(msg: str) -> None:
        if not simple_mode:
            print(msg)

    ply_display = os.path.relpath(ply_path)
    log(f"\nProcessing source point cloud: {ply_display}")

    source_pcd_full = read_point_cloud(ply_path)
    if not source_pcd_full.has_points():
        log("    [WARN] Source cloud is empty, skipping.")
        return _empty_result(ply_path, "SKIPPED_EMPTY")

    png_path = find_png_in_same_dir(ply_path)
    if not png_path or not Path(png_path).exists():
        log("    [WARN] No companion PNG image found, skipping.")
        return _empty_result(ply_path, "SKIPPED_NO_IMAGE")

    log(f"    > Running YOLO detection on {os.path.basename(png_path)}")
    inference_start = time.perf_counter()
    
    # 获取配置参数（使用修复版配置）
    conf_thres = getattr(config, "YOLO_CONF_THRES", 0.25)
    yolo_classes = getattr(config, "YOLO_CLASSES", None)
    camera_intrinsics = getattr(config, "CAMERA_INTRINSICS", None)
    camera_extrinsics = getattr(config, "CAMERA_EXTRINSICS", None)
    roi_method = getattr(config, "ROI_GENERATION_METHOD", "frustum")
    min_roi_points = getattr(config, "MIN_ROI_POINTS", 50)
    use_fast_reg = getattr(config, "USE_FAST_REGISTRATION", True)
    voxel_size = getattr(config, "VOXEL_SIZE", 0.05)
    iou_threshold = getattr(config, "IOU_THRESHOLD", 0.4)
    visualization_enabled = getattr(config, "VISUALIZATION_ENABLED", False)
    
    detection = session.detector.detect(
        png_path,
        conf=float(conf_thres),
        classes=yolo_classes,
    )
    time_inference = time.perf_counter() - inference_start

    raw_boxes = detection.get("boxes", [])
    boxes_np = (
        np.array(raw_boxes, dtype=int).reshape(-1, 4)
        if raw_boxes
        else np.empty((0, 4), dtype=int)
    )
    if boxes_np.size == 0:
        log("    [WARN] YOLO detected no objects, skipping.")
        return _empty_result(
            ply_path,
            "SKIPPED_NO_DETECTION",
            detections=0,
            time_inference=float(time_inference),
        )

    log(f"    > Detected {len(boxes_np)} YOLO boxes; performing ROI crop.")
    source_pcd_cropped = enhanced_crop_pcd_by_yolo_boxes(
        source_pcd_full,
        boxes_np,
        camera_intrinsics,
        camera_extrinsics,
        method=roi_method,
    )
    if len(source_pcd_cropped.points) < min_roi_points:
        log("    [WARN] ROI crop returned too few points, skipping.")
        return _empty_result(
            ply_path,
            "SKIPPED_INSUFFICIENT_POINTS",
            detections=boxes_np.shape[0],
            time_inference=float(time_inference),
        )

    log("    > Running registration pipeline...")
    try:
        # 始终使用fast版本，因为它已经包含了完整功能
        transform_matrix, time_registration = robust_registration_with_yolo_guidance_fast(
            source_pcd_cropped,
            session.target_pcd_cropped,
            boxes_np,
            camera_intrinsics,
            voxel_size,
            target_index=session.target_index,
        )
    except Exception as exc:
        log(f"    [WARN] Registration failed: {exc}")
        # 回退到基础配准
        from ..core import registration as fallback_reg  # Lazy import to avoid cycles

        try:
            log("    > Falling back to baseline ICP registration...")
            transform_matrix, time_registration = fallback_reg.registration(
                source_pcd_cropped,
                session.target_pcd_cropped,
                voxel_size,
            )
        except Exception as inner_exc:
            log(f"    [WARN] Fallback registration failed as well: {inner_exc}")
            return _empty_result(
                ply_path,
                f"REG_FAILED_{inner_exc}",
                detections=boxes_np.shape[0],
                time_inference=float(time_inference),
            )

    log("    > Verifying registration via YOLO projection IoU...")
    transform_final, status, time_verification = verification.verify_and_refine_pose(
        session.detector.model,
        source_pcd_cropped,
        session.target_pcd_cropped,
        transform_matrix,
        camera_intrinsics,
        session.bbox_meshes,  # 使用修复版本的bbox_meshes
        ply_path,
        iou_threshold,
        voxel_size,
        detector=session.detector,
        detection=cast(Dict[str, object], detection),
        simple_mode=simple_mode,
    )

    aligned = copy.deepcopy(source_pcd_cropped).transform(transform_final)
    eval_res = o3d.pipelines.registration.evaluate_registration(
        aligned, session.target_pcd_cropped, voxel_size * 0.4
    )

    result = Result(
        file=ply_path,
        transform=transform_final,
        status=status,
        time_registration=float(time_registration),
        time_inference=float(time_inference),
        time_verification=float(time_verification),
        fitness=float(eval_res.fitness),
        rmse=float(eval_res.inlier_rmse),
        iou=_parse_iou(status),
        detections=boxes_np.shape[0],
    )

    log(
        f"    > Result: status={result.status}, "
        f"fitness={result.fitness:.4f}, rmse={result.rmse:.5f}, "
        f"IoU={result.iou:.4f}"
    )

    if visualization_enabled:
        if not simple_mode:
            print("    > Display final alignment result")
        final_vis = copy.deepcopy(source_pcd_cropped).transform(transform_final)
        display_pcds(
            [final_vis, session.target_pcd_cropped],
            window_title="Final Alignment Result (FIXED)",
        )
    return result
