# src/utils/improved_geometry_utils.py
# -*- coding: utf-8 -*-
"""
改进几何工具：
- LiDAR→相机坐标变换
- 更鲁棒的视锥体裁剪（多策略）
- 多框裁剪（索引直连，避免逐点KDTree）
- IoU/匈牙利匹配
- 综合配准评估
- 视锥体裁剪可视化
"""
from __future__ import annotations
import os
from typing import Tuple, List, Dict, Optional
import numpy as np
import open3d as o3d
import cv2
import copy
from scipy.optimize import linear_sum_assignment


def transform_points_lidar_to_camera(points_3d: np.ndarray,
                                     T_cam_lidar: np.ndarray) -> np.ndarray:
    """将 LiDAR 坐标的点变换到相机坐标系。"""
    print(f"    [LOG][tf L->C] N={len(points_3d)}  using T_cam_lidar")
    pts_h = np.hstack([points_3d, np.ones((points_3d.shape[0], 1))])  # (N,4)
    cam_h = (T_cam_lidar @ pts_h.T).T
    return cam_h[:, :3]


def improved_project_points_to_image(points_3d: np.ndarray,
                                     intrinsics: o3d.camera.PinholeCameraIntrinsic,
                                     T_cam_lidar: Optional[np.ndarray] = None
                                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    支持可选 LiDAR→相机外参的 3D→2D 投影。
    返回: pixels(M,2), depths(M,), valid_indices(M,)
    """
    K = intrinsics.intrinsic_matrix
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    W, H = intrinsics.width, intrinsics.height
    print(f"    [LOG][proj] N={len(points_3d)} K=({W}x{H}) fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} "
          f"T={'I' if T_cam_lidar is None else 'provided'}")

    P = transform_points_lidar_to_camera(points_3d, T_cam_lidar) if T_cam_lidar is not None else points_3d
    front = P[:, 2] > 0.1
    idx = np.where(front)[0]
    print(f"    [LOG][proj] front(z>0.1): {idx.size}/{len(P)}")

    if idx.size == 0:
        return (np.empty((0, 2), dtype=int),
                np.empty((0,), dtype=float),
                np.empty((0,), dtype=int))

    P = P[idx]
    u = (P[:, 0] * fx / P[:, 2] + cx)
    v = (P[:, 1] * fy / P[:, 2] + cy)

    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    print(f"    [LOG][proj] in-bounds: {np.count_nonzero(inb)} / {len(P)}  "
          f"umin={np.min(u):.1f} umax={np.max(u):.1f} vmin={np.min(v):.1f} vmax={np.max(v):.1f}")

    if not np.any(inb):
        return (np.empty((0, 2), dtype=int),
                np.empty((0,), dtype=float),
                np.empty((0,), dtype=int))

    u = np.round(u[inb]).astype(int)
    v = np.round(v[inb]).astype(int)
    pixels = np.stack([u, v], axis=1)
    depths = P[inb, 2]
    final_idx = idx[inb]
    return pixels, depths, final_idx


def improved_frustum_crop(pcd: o3d.geometry.PointCloud,
                          bbox: np.ndarray,
                          intrinsics: o3d.camera.PinholeCameraIntrinsic,
                          T_cam_lidar: np.ndarray,
                          depth_strategy: str = "adaptive",
                          depth_percentile: float = 0.95,
                          return_indices: bool = False):
    """
    视锥体裁剪：
    - fixed: 以最远点 z_max 为基准，保留 [z_max-0.2, z_max]
    - adaptive: 均值±2σ 截断
    - percentile: 中心 p 区间（p=0.95 → 2.5%~97.5%）

    返回:
        return_indices=False → o3d.geometry.PointCloud
        return_indices=True  → (pcd, indices[np.ndarray])
    """
    if len(pcd.points) == 0:
        print("    [LOG][frustum] empty pcd -> return empty")
        return (o3d.geometry.PointCloud(), np.array([], dtype=int)) if return_indices else o3d.geometry.PointCloud()

    print(f"    [LOG][frustum] bbox={bbox} K=({intrinsics.width}x{intrinsics.height}) strat={depth_strategy}")
    pts = np.asarray(pcd.points)
    pixels, depths, valid_idx = improved_project_points_to_image(pts, intrinsics, T_cam_lidar)
    if pixels.size == 0:
        print("    ⚠️ 无可投影点")
        return (o3d.geometry.PointCloud(), np.array([], dtype=int)) if return_indices else o3d.geometry.PointCloud()

    x1, y1, x2, y2 = map(float, bbox)
    in_box = (pixels[:, 0] >= x1) & (pixels[:, 0] <= x2) & \
             (pixels[:, 1] >= y1) & (pixels[:, 1] <= y2)
    in_count = int(np.count_nonzero(in_box))
    print(f"    [LOG][frustum] projected in-box = {in_count}")

    if not np.any(in_box):
        print("    ⚠️ 无点落入该检测框")
        return (o3d.geometry.PointCloud(), np.array([], dtype=int)) if return_indices else o3d.geometry.PointCloud()

    z = depths[in_box]
    idx_in = valid_idx[in_box]
    print(f"    [LOG][frustum] z stats: min={float(np.min(z)):.3f} max={float(np.max(z)):.3f} "
          f"mean={float(np.mean(z)):.3f} std={float(np.std(z)):.3f}")

    if depth_strategy == "fixed":
        z_max = float(np.max(z))
        z_min = z_max - 0.2
        keep = (z >= z_min) & (z <= z_max)

    elif depth_strategy == "adaptive":
        mu, sigma = float(np.mean(z)), float(np.std(z))
        z_min = max(np.min(z), mu - 2.0 * sigma)
        z_max = min(np.max(z), mu + 2.0 * sigma)
        keep = (z >= z_min) & (z <= z_max)

    elif depth_strategy == "percentile":
        tail = (1.0 - float(depth_percentile)) * 50.0
        lower, upper = tail, 100.0 - tail
        z_min = float(np.percentile(z, lower))
        z_max = float(np.percentile(z, upper))
        keep = (z >= z_min) & (z <= z_max)

    else:
        raise ValueError(f"未知深度策略: {depth_strategy}")

    final_idx = idx_in[keep]
    if final_idx.size == 0:
        print("    ⚠️ 深度过滤后无点")
        return (o3d.geometry.PointCloud(), np.array([], dtype=int)) if return_indices else o3d.geometry.PointCloud()

    cropped = pcd.select_by_index(final_idx)
    print(f"    > 视锥体切割完成: 保留 {final_idx.size} 点 (策略: {depth_strategy})")
    print(f"    [LOG][frustum] keep z∈[{locals().get('z_min', float('nan')):.3f},"
          f"{locals().get('z_max', float('nan')):.3f}]")
    return (cropped, final_idx) if return_indices else cropped


def multi_box_frustum_crop(pcd: o3d.geometry.PointCloud,
                           yolo_boxes: np.ndarray,
                           intrinsics: o3d.camera.PinholeCameraIntrinsic,
                           T_cam_lidar: np.ndarray,
                           depth_strategy: str = "adaptive") -> o3d.geometry.PointCloud:
    """
    多框视锥体裁剪：直接合并每个框的原始索引，避免逐点 KDTree 回溯。
    """
    if yolo_boxes is None or yolo_boxes.size == 0:
        print("    ⚠️ 未提供 YOLO 检测框")
        return pcd

    print(f"    [LOG][multi-frustum] boxes={len(yolo_boxes)} pcd_pts={len(pcd.points)} strat={depth_strategy}")
    all_idx: List[np.ndarray] = []
    for i, box in enumerate(yolo_boxes):
        print(f"    > 处理检测框 {i + 1}/{len(yolo_boxes)}: {box}")
        cropped, idx = improved_frustum_crop(
            pcd, box, intrinsics, T_cam_lidar, depth_strategy, return_indices=True
        )
        print(f"      [LOG][multi-frustum] keep idx={len(idx)}")
        if idx.size > 0:
            all_idx.append(idx)

    if not all_idx:
        print("    ⚠️ 所有检测框均未产生有效点")
        return o3d.geometry.PointCloud()

    unique_idx = np.unique(np.concatenate(all_idx))
    final_pcd = pcd.select_by_index(unique_idx)
    print(f"    > 多框切割完成: 合计保留 {unique_idx.size} 点")
    return final_pcd


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """两个 [x1,y1,x2,y2] 框的 IoU。"""
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    if x2 <= x1 or y2 <= y1:
        iou = 0.0
        print(f"    [LOG][IoU] no overlap -> 0.0, pred={np.array(box1).astype(int)}, det={np.array(box2).astype(int)}")
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (float(box1[2]) - float(box1[0])) * (float(box1[3]) - float(box1[1]))
    a2 = (float(box2[2]) - float(box2[0])) * (float(box2[3]) - float(box2[1]))
    union = a1 + a2 - inter
    iou = float(inter / union) if union > 0 else 0.0
    print(f"    [LOG][IoU] pred={np.array(box1).astype(int)}, det={np.array(box2).astype(int)}, iou={iou:.4f}")
    return iou


def optimal_box_matching(predicted_boxes: List[Tuple[int, int, int, int]],
                         detected_boxes: np.ndarray,
                         min_iou_threshold: float = 0.3) -> Tuple[List[Tuple[int, int, float]], float]:
    """
    匈牙利最优匹配，返回匹配对与平均 IoU（含未匹配惩罚）。
    """
    if len(predicted_boxes) == 0 or detected_boxes is None or len(detected_boxes) == 0:
        print("    [LOG][hungarian] empty inputs -> avgIoU=0")
        return [], 0.0

    print(f"    [LOG][hungarian] Npred={len(predicted_boxes)} Ndet={len(detected_boxes)}")
    C = np.zeros((len(predicted_boxes), len(detected_boxes)), dtype=float)
    for i, pb in enumerate(predicted_boxes):
        for j, db in enumerate(detected_boxes):
            C[i, j] = calculate_iou(np.array(pb, dtype=float), np.array(db, dtype=float))

    r, c = linear_sum_assignment(-C)  # 最大化 IoU
    pairs: List[Tuple[int, int, float]] = []
    total = 0.0
    for i, j in zip(r, c):
        iou = float(C[i, j])
        if iou >= min_iou_threshold:
            pairs.append((i, j, iou))
            total += iou
    denom = max(len(predicted_boxes), len(detected_boxes))
    avg_iou = total / denom if denom > 0 else 0.0
    print(f"    > 匹配 {len(pairs)}/{denom} 个，平均 IoU={avg_iou:.4f}")
    return pairs, avg_iou


def comprehensive_registration_evaluation(source_pcd: o3d.geometry.PointCloud,
                                          target_pcd: o3d.geometry.PointCloud,
                                          transform: np.ndarray,
                                          voxel_size: float) -> Dict[str, object]:
    """
    综合评估：Open3D fitness/RMSE + 多尺度 + 最近邻重叠。
    """
    print(f"    [LOG][eval-reg] src_pts={len(source_pcd.points)} tgt_pts={len(target_pcd.points)} voxel={voxel_size}")
    src_tf = copy.deepcopy(source_pcd).transform(transform)
    res = o3d.pipelines.registration.evaluate_registration(
        src_tf, target_pcd, voxel_size * 1.5
    )
    print(f"    [LOG][eval-reg] base fitness={float(res.fitness):.4f} rmse={float(res.inlier_rmse):.4f}")

    # 多尺度
    multi = {}
    for s in [0.01, 0.02, 0.05, 0.1]:
        r = o3d.pipelines.registration.evaluate_registration(src_tf, target_pcd, s)
        multi[f"scale_{s}"] = {'fitness': float(r.fitness), 'rmse': float(r.inlier_rmse)}
        print(f"      [LOG][eval-reg] scale={s:.2f} fitness={float(r.fitness):.4f} rmse={float(r.inlier_rmse):.4f}")

    # 最近邻重叠
    src_pts = np.asarray(src_tf.points)
    tgt_pts = np.asarray(target_pcd.points)
    if src_pts.size > 0 and tgt_pts.size > 0:
        kdt = o3d.geometry.KDTreeFlann(target_pcd)
        dist = []
        for p in src_pts:
            _, _, d = kdt.search_knn_vector_3d(p, 1)
            dist.append(float(np.sqrt(d[0])))
        dist = np.asarray(dist, dtype=float)
        overlap = float(np.mean(dist < voxel_size))
        mean_d = float(np.mean(dist))
        median_d = float(np.median(dist))
        print(f"    [LOG][eval-reg] overlap={overlap:.4f} mean_d={mean_d:.4f} median_d={median_d:.4f}")
    else:
        overlap, mean_d, median_d = 0.0, float('inf'), float('inf')
        print("    [LOG][eval-reg] empty points for NN overlap metric")

    return {
        'fitness': float(res.fitness),
        'inlier_rmse': float(res.inlier_rmse),
        'multi_scale_scores': multi,
        'overlap_ratio': overlap,
        'mean_distance': mean_d,
        'median_distance': median_d,
        'num_source_points': int(len(src_pts)),
        'num_target_points': int(len(tgt_pts)),
    }


def visualize_frustum_cutting(pcd: o3d.geometry.PointCloud,
                              yolo_boxes: np.ndarray,
                              intrinsics: o3d.camera.PinholeCameraIntrinsic,
                              T_cam_lidar: np.ndarray,
                              image_path: Optional[str] = None) -> None:
    """
    视锥体裁剪可视化：背景为真实图像（若有）或深度伪彩；叠加投影点和 2D 框。
    """
    if len(pcd.points) == 0:
        print("    [LOG][viz-frustum] empty pcd -> skip")
        return

    pts = np.asarray(pcd.points)
    pixels, depths, _ = improved_project_points_to_image(pts, intrinsics, T_cam_lidar)
    if pixels.size == 0:
        print("    ⚠️ 无可投影点")
        return

    H, W = intrinsics.height, intrinsics.width
    print(f"    [LOG][viz-frustum] canvas (W,H)=({W},{H}) boxes={0 if yolo_boxes is None else len(yolo_boxes)}")
    if image_path and os.path.exists(image_path):
        bg = cv2.imread(image_path)
        if bg is None or bg.shape[1] != W or bg.shape[0] != H:
            bg = cv2.resize(bg, (W, H))
    else:
        depth_img = np.zeros((H, W), dtype=np.float32)
        depth_img[pixels[:, 1], pixels[:, 0]] = depths
        if float(np.max(depth_img)) > 0:
            depth_norm = (depth_img / np.max(depth_img) * 255).astype(np.uint8)
            bg = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
        else:
            bg = np.zeros((H, W, 3), dtype=np.uint8)

    # 点投影
    for x, y in pixels:
        cv2.circle(bg, (int(x), int(y)), 1, (255, 255, 255), -1)

    # 画 YOLO 框
    if yolo_boxes is not None:
        for i, (x1, y1, x2, y2) in enumerate(yolo_boxes.astype(int)):
            cv2.rectangle(bg, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(bg, f'Box {i + 1}', (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imshow('Frustum Cutting Visualization', bg)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
