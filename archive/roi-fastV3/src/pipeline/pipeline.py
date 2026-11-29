# -*- coding: utf-8 -*-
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

from .. import config
from ..core import verification
from ..core.robust_registration_optimized import (
    robust_registration_with_yolo_guidance_fast,
)
from ..utils.detector import YoloDetector, get_global_detector
from ..utils.file_utils import find_png_in_same_dir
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


def _build_bbox_meshes() -> List[o3d.geometry.TriangleMesh]:
    with open(config.BBOX_POSE_FILE, "r", encoding="utf-8") as f:
        bboxes_data = json.load(f)

    meshes: List[o3d.geometry.TriangleMesh] = []
    for bbox_info in bboxes_data.values():
        relative_matrix = np.array(bbox_info["relative_matrix"], dtype=float)
        dims = np.array(bbox_info["dimensions"], dtype=float)

        mesh = o3d.geometry.TriangleMesh.create_box(
            width=dims[0], height=dims[1], depth=dims[2]
        )
        mesh.translate(-dims / 2.0)
        mesh.transform(relative_matrix)
        mesh.paint_uniform_color([0.0, 1.0, 0.0])
        meshes.append(mesh)
    return meshes


def build_session() -> Session:
    simple_mode = bool(getattr(config, "SIMPLE_LOG_OUTPUT", False))

    def log(msg: str) -> None:
        if not simple_mode:
            print(msg)

    log("    > Loading global YOLO detector...")
    detector = get_global_detector()

    log(f"    > Loading target point cloud: {config.TARGET_MODEL_FILE}")
    target_pcd_full = o3d.io.read_point_cloud(str(config.TARGET_MODEL_FILE))
    if not target_pcd_full.has_points():
        raise RuntimeError(
            f"Target point cloud '{config.TARGET_MODEL_FILE}' contains no points."
        )
    log(f"      Loaded target cloud with {len(target_pcd_full.points)} points.")

    log("    > Cropping target point cloud with ROI definition...")
    target_pcd_cropped = get_target_pcd_in_roi(
        target_pcd_full, str(config.BBOX_POSE_FILE)
    )
    log(
        f"      Cropped target cloud retains {len(target_pcd_cropped.points)} points."
    )

    log("    > Building ROI meshes...")
    bbox_meshes = _build_bbox_meshes()
    log(f"      Prepared {len(bbox_meshes)} ROI meshes.")

    log("    > Building reusable target index...")
    target_index = build_target_index(target_pcd_cropped, config.VOXEL_SIZE)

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
    ply_path = str(ply_path)
    simple_mode = bool(getattr(config, "SIMPLE_LOG_OUTPUT", False))

    def log(msg: str) -> None:
        if not simple_mode:
            print(msg)

    ply_display = os.path.relpath(ply_path)
    log(f"\nProcessing source point cloud: {ply_display}")

    source_pcd_full = o3d.io.read_point_cloud(ply_path)
    if not source_pcd_full.has_points():
        log("    [WARN] Source cloud is empty, skipping.")
        return _empty_result(ply_path, "SKIPPED_EMPTY")

    png_path = find_png_in_same_dir(ply_path)
    if not png_path or not Path(png_path).exists():
        log("    [WARN] No companion PNG image found, skipping.")
        return _empty_result(ply_path, "SKIPPED_NO_IMAGE")

    log(f"    > Running YOLO detection on {os.path.basename(png_path)}")
    inference_start = time.perf_counter()
    detection = session.detector.detect(
        png_path,
        conf=float(getattr(config, "YOLO_CONF_THRES", 0.25)),
        classes=getattr(config, "YOLO_CLASSES", None),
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
        config.CAMERA_INTRINSICS,
        config.CAMERA_EXTRINSICS,
        method=getattr(config, "ROI_GENERATION_METHOD", "frustum"),
    )
    if len(source_pcd_cropped.points) < getattr(config, "MIN_ROI_POINTS", 50):
        log("    [WARN] ROI crop returned too few points, skipping.")
        return _empty_result(
            ply_path,
            "SKIPPED_INSUFFICIENT_POINTS",
            detections=boxes_np.shape[0],
            time_inference=float(time_inference),
        )

    log("    > Running registration pipeline...")
    fast_path = getattr(config, "USE_FAST_REGISTRATION", True)
    try:
        # 始终使用fast版本，因为它已经包含了完整功能
        transform_matrix, time_registration = robust_registration_with_yolo_guidance_fast(
            source_pcd_cropped,
            session.target_pcd_cropped,
            boxes_np,
            config.CAMERA_INTRINSICS,
            config.VOXEL_SIZE,
            target_index=session.target_index,
        )
    except Exception as exc:
        log(f"    [WARN] Registration failed: {exc}")
        from ..core import registration as fallback_reg  # Lazy import to avoid cycles

        try:
            log("    > Falling back to baseline ICP registration...")
            transform_matrix, time_registration = fallback_reg.registration(
                source_pcd_cropped,
                session.target_pcd_cropped,
                config.VOXEL_SIZE,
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
        config.CAMERA_INTRINSICS,
        session.bbox_meshes,
        ply_path,
        getattr(config, "IOU_THRESHOLD", 0.4),
        config.VOXEL_SIZE,
        detector=session.detector,
        detection=cast(Dict[str, object], detection),  # TypedDict在运行时就是Dict
        simple_mode=simple_mode,
    )

    aligned = copy.deepcopy(source_pcd_cropped).transform(transform_final)
    eval_res = o3d.pipelines.registration.evaluate_registration(
        aligned, session.target_pcd_cropped, config.VOXEL_SIZE * 0.4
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

    if getattr(config, "VISUALIZATION_ENABLED", False):
        if not simple_mode:
            print("    > Display final alignment result")
        final_vis = copy.deepcopy(source_pcd_cropped).transform(transform_final)
        display_pcds(
            [final_vis, session.target_pcd_cropped],
            window_title="Final Alignment Result",
        )
    return result
