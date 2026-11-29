# src/utils/geometry_utils.py
# -*- coding: utf-8 -*-
"""
基础几何工具：
- 点云/包围盒投影
- 基于 YOLO 框的简单 ROI 切割
- 点云→深度/法线/索引图
- 阴影图渲染
"""
from __future__ import annotations
import copy
from typing import Dict, Tuple, List
import numpy as np
import open3d as o3d
import cv2


def project_points_to_image(points_3d: np.ndarray,
                            intrinsics: o3d.camera.PinholeCameraIntrinsic
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    将3D点投影到2D图像平面。

    Args:
        points_3d: (N, 3) 的3D点数组（相机坐标系）
        intrinsics: 相机内参（Open3D 对象）

    Returns:
        pixels: (M, 2) 的2D像素坐标（仅保留在相机前方且落入成像平面的点）
        depths: (M,) 投影点的深度值 (Z)
        valid_indices: (M,) 对应于原始 points_3d 的索引
    """
    K = intrinsics.intrinsic_matrix
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    W, H = intrinsics.width, intrinsics.height

    # 仅保留在相机前方的点
    valid_mask = points_3d[:, 2] > 1e-6
    valid_indices = np.where(valid_mask)[0]
    if valid_indices.size == 0:
        return (np.empty((0, 2), dtype=int),
                np.empty((0,), dtype=float),
                np.empty((0,), dtype=int))

    P = points_3d[valid_indices]
    u = (P[:, 0] * fx / P[:, 2] + cx)
    v = (P[:, 1] * fy / P[:, 2] + cy)

    # 仅保留落入图像范围的点
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not np.any(in_img):
        return (np.empty((0, 2), dtype=int),
                np.empty((0,), dtype=float),
                np.empty((0,), dtype=int))

    u = np.round(u[in_img]).astype(int)
    v = np.round(v[in_img]).astype(int)
    pixels = np.stack([u, v], axis=1)
    depths = P[in_img, 2]
    final_indices = valid_indices[in_img]
    return pixels, depths, final_indices


def crop_pcd_by_yolo_boxes(pcd: o3d.geometry.PointCloud,
                           yolo_boxes: np.ndarray,
                           intrinsics: o3d.camera.PinholeCameraIntrinsic,
                           depth_offset: float = 0.132
                           ) -> o3d.geometry.PointCloud:
    """
    根据 YOLO 2D 检测框切割点云（相机坐标系点云）。

    策略：对每个2D框，选取投影落入框内的点，找该集合最远深度 z_max，
    保留 [z_max - depth_offset, z_max] 的点。

    Args:
        pcd: 源点云（相机坐标系）
        yolo_boxes: (N, 4) [x1,y1,x2,y2]
        intrinsics: Open3D 相机内参
        depth_offset: 以米为单位的回退距离

    Returns:
        裁剪后的点云
    """
    if yolo_boxes is None or yolo_boxes.size == 0:
        print("    ⚠️ 未提供 YOLO 检测框，返回原始点云")
        return pcd

    pts = np.asarray(pcd.points)
    if pts.size == 0:
        return o3d.geometry.PointCloud()

    pixels, depths, valid_idx = project_points_to_image(pts, intrinsics)
    if pixels.size == 0:
        print("    ⚠️ 投影后无有效点，返回空点云")
        return o3d.geometry.PointCloud()

    keep_global_idx: List[int] = []
    for (x1, y1, x2, y2) in yolo_boxes:
        in_box = (pixels[:, 0] >= x1) & (pixels[:, 0] < x2) & \
                 (pixels[:, 1] >= y1) & (pixels[:, 1] < y2)
        if not np.any(in_box):
            continue
        z_max = float(np.max(depths[in_box]))
        z_min = z_max - depth_offset
        keep_local = in_box & (depths >= z_min) & (depths <= z_max)
        if np.any(keep_local):
            keep_global_idx.extend(valid_idx[keep_local].tolist())

    if not keep_global_idx:
        print("    ⚠️ YOLO 框+深度过滤后无点，返回空点云")
        return o3d.geometry.PointCloud()

    unique_idx = np.unique(np.asarray(keep_global_idx, dtype=int))
    cropped = pcd.select_by_index(unique_idx)
    print(f"    > 根据 {len(yolo_boxes)} 个 YOLO 框裁剪，保留 {len(unique_idx)} 点")
    return cropped


def _get_box_points(obj) -> np.ndarray:
    """兼容 OBB/AABB/TriangleMesh，返回 (8,3) box corner 点。"""
    if hasattr(obj, "get_box_points"):
        return np.asarray(obj.get_box_points())
    if hasattr(obj, "get_axis_aligned_bounding_box"):
        return np.asarray(obj.get_axis_aligned_bounding_box().get_box_points())
    raise TypeError(f"Unsupported box type: {type(obj)}")


def project_boxes_to_2d(bounding_box_list,
                        transform_matrix: np.ndarray,
                        intrinsics: o3d.camera.PinholeCameraIntrinsic
                        ) -> List[Tuple[int, int, int, int]]:
    """
    将3D包围盒（OBB/AABB/mesh→AABB）投影为2D矩形框。
    通过取 8 个角点 → 齐次 → 乘 transform → 透视投影 → 求包围矩形。
    """
    K = intrinsics.intrinsic_matrix
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    W, H = intrinsics.width, intrinsics.height

    boxes_2d: List[Tuple[int, int, int, int]] = []
    for obj in bounding_box_list:
        corners = _get_box_points(obj)  # (8,3)
        corners_h = np.hstack([corners, np.ones((corners.shape[0], 1))])  # (8,4)
        corners_cam = (transform_matrix @ corners_h.T).T[:, :3]

        front = corners_cam[:, 2] > 1e-6
        if not np.any(front):
            continue
        pc = corners_cam[front]

        u = (pc[:, 0] * fx / pc[:, 2] + cx)
        v = (pc[:, 1] * fy / pc[:, 2] + cy)

        x1, y1 = int(max(0, np.min(u))), int(max(0, np.min(v)))
        x2, y2 = int(min(W - 1, np.max(u))), int(min(H - 1, np.max(v)))
        if x1 < x2 and y1 < y2:
            boxes_2d.append((x1, y1, x2, y2))
    return boxes_2d


def project_pcd_to_maps(pcd: o3d.geometry.PointCloud,
                        intrinsics: o3d.camera.PinholeCameraIntrinsic,
                        voxel_size: float,
                        create_index_map: bool = False
                        ) -> Dict[str, np.ndarray]:
    """
    点云→深度/法线/（可选）索引图，简单 Z-buffer（近点覆盖远点）
    """
    W, H = intrinsics.width, intrinsics.height
    fx, fy = intrinsics.get_focal_length()
    cx, cy = intrinsics.get_principal_point()

    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

    pts = np.asarray(pcd.points)
    nrm = np.asarray(pcd.normals)
    depth = np.zeros((H, W), dtype=np.float32)
    normal = np.zeros((H, W, 3), dtype=np.float32)
    index_map = np.full((H, W), -1, dtype=np.int32) if create_index_map else None

    valid = np.where(pts[:, 2] > 1e-6)[0]
    if valid.size == 0:
        maps = {'depth': depth, 'normal': normal}
        if create_index_map:
            maps['index'] = index_map
        return maps

    P = pts[valid]
    N = nrm[valid]
    u = np.round(P[:, 0] * fx / P[:, 2] + cx).astype(int)
    v = np.round(P[:, 1] * fy / P[:, 2] + cy).astype(int)

    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not np.any(inb):
        maps = {'depth': depth, 'normal': normal}
        if create_index_map:
            maps['index'] = index_map
        return maps

    u, v = u[inb], v[inb]
    P_in, N_in = P[inb], N[inb]
    valid_idx_in = valid[inb]

    # 远到近写入，保证近点覆盖
    order = np.argsort(P_in[:, 2])  # 升序：近→远
    for i in order[::-1]:  # 先写远点
        depth[v[i], u[i]] = P_in[i, 2]
        normal[v[i], u[i]] = N_in[i]
        if create_index_map:
            index_map[v[i], u[i]] = valid_idx_in[i]

    maps = {'depth': depth, 'normal': normal}
    if create_index_map:
        maps['index'] = index_map
    return maps


def pcd_to_shaded_image(pcd_maps: Dict[str, np.ndarray]) -> np.ndarray:
    """
    基于法线的简易"山体阴影"图（灰度）
    """
    normal_map = pcd_maps['normal']  # (H,W,3)
    H, W = normal_map.shape[:2]
    if H == 0 or W == 0:
        return np.zeros((H, W), dtype=np.uint8)

    light = np.array([-0.577, -0.577, 0.577], dtype=np.float32)  # 倾斜方向
    norm = np.linalg.norm(normal_map, axis=2, keepdims=True)
    valid = norm > 1e-6
    shaded = np.zeros((H, W), dtype=np.uint8)
    if np.any(valid):
        n_unit = np.zeros_like(normal_map)
        valid_mask = valid.squeeze()
        # 修复广播错误：确保norm维度匹配
        norm_valid = norm[valid_mask]
        normal_valid = normal_map[valid_mask]
        n_unit[valid_mask] = (normal_valid / norm_valid).astype(np.float32)
        dot = (n_unit * light).sum(axis=2)
        img = np.clip((dot * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
        shaded = img
        # 提升对比
        if np.any(shaded):
            shaded = cv2.equalizeHist(shaded)
    return shaded


def get_target_pcd_in_roi(target_pcd_full: o3d.geometry.PointCloud, 
                         bbox_pose_file: str) -> o3d.geometry.PointCloud:
    """
    根据3D包围盒配置文件切割目标点云，保留ROI区域
    
    Args:
        target_pcd_full: 完整的目标点云
        bbox_pose_file: 包围盒配置文件路径（JSON格式）
        
    Returns:
        裁剪后的目标点云
    """
    import json
    
    try:
        with open(bbox_pose_file, 'r') as f:
            bboxes_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"    ⚠️ 无法加载包围盒配置文件 {bbox_pose_file}: {e}")
        print("    > 返回原始目标点云")
        return target_pcd_full
    
    if not bboxes_data:
        print("    ⚠️ 包围盒配置文件为空，返回原始目标点云")
        return target_pcd_full
    
    # 创建所有ROI的联合包围盒
    all_roi_points = []
    
    for roi_name, bbox_info in bboxes_data.items():
        try:
            # 获取包围盒参数
            relative_matrix = np.array(bbox_info['relative_matrix'])
            dimensions = np.array(bbox_info['dimensions'])
            
            # 创建包围盒的8个顶点（局部坐标）
            w, h, d = dimensions
            bbox_corners = np.array([
                [-w/2, -h/2, -d/2],
                [+w/2, -h/2, -d/2],
                [+w/2, +h/2, -d/2],
                [-w/2, +h/2, -d/2],
                [-w/2, -h/2, +d/2],
                [+w/2, -h/2, +d/2],
                [+w/2, +h/2, +d/2],
                [-w/2, +h/2, +d/2],
            ])
            
            # 应用变换矩阵到世界坐标
            corners_homogeneous = np.hstack([bbox_corners, np.ones((8, 1))])
            world_corners = (relative_matrix @ corners_homogeneous.T).T[:, :3]
            all_roi_points.extend(world_corners)
            
        except (KeyError, ValueError) as e:
            print(f"    ⚠️ 处理ROI '{roi_name}' 时出错: {e}")
            continue
    
    if not all_roi_points:
        print("    ⚠️ 无有效的ROI包围盒，返回原始目标点云")
        return target_pcd_full
    
    # 计算所有ROI点的总包围盒
    all_roi_points = np.array(all_roi_points)
    min_bound = np.min(all_roi_points, axis=0)
    max_bound = np.max(all_roi_points, axis=0)
    
    # 创建包围盒并裁剪点云
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
    target_pcd_cropped = target_pcd_full.crop(bbox)
    
    print(f"    > 目标点云ROI裁剪完成: {len(target_pcd_cropped.points)}/{len(target_pcd_full.points)} 个点"
          f" ({100.0 * len(target_pcd_cropped.points) / len(target_pcd_full.points):.1f}%)")
    
    return target_pcd_cropped


def apply_unified_roi_to_source_pcd(source_pcd_frustum: o3d.geometry.PointCloud,
                                   bbox_pose_file: str,
                                   transform_hint: np.ndarray | None = None) -> o3d.geometry.PointCloud:
    """
    新增：对经过视锥切割的源点云应用统一的ROI包围盒进行二次切割
    
    Args:
        source_pcd_frustum: 经过视锥切割的源点云
        bbox_pose_file: 包围盒配置文件路径（JSON格式）
        transform_hint: 可选的变换矩阵提示（用于坐标对齐）
        
    Returns:
        经过统一ROI切割的源点云
    """
    import json
    
    print("    > 应用统一ROI包围盒进行二次切割...")
    
    try:
        with open(bbox_pose_file, 'r') as f:
            bboxes_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"    ⚠️ 无法加载包围盒配置文件: {e}")
        print("    > 跳过统一ROI切割，返回视锥切割结果")
        return source_pcd_frustum
    
    if not bboxes_data:
        print("    ⚠️ 包围盒配置文件为空，返回视锥切割结果")
        return source_pcd_frustum
    
    # 如果提供了变换提示，先应用逆变换将源点云对齐到目标坐标系
    source_pcd_aligned = copy.deepcopy(source_pcd_frustum)
    if transform_hint is not None:
        try:
            # 应用逆变换，将源点云变换到目标坐标系
            inverse_transform = np.linalg.inv(transform_hint)
            source_pcd_aligned.transform(inverse_transform)
            print(f"    > 应用变换提示对齐坐标系")
        except np.linalg.LinAlgError:
            print("    ⚠️ 变换矩阵不可逆，跳过坐标对齐")
    
    # 创建所有ROI的联合包围盒（与目标点云相同的方法）
    all_roi_points = []
    
    for roi_name, bbox_info in bboxes_data.items():
        try:
            # 获取包围盒参数
            relative_matrix = np.array(bbox_info['relative_matrix'])
            dimensions = np.array(bbox_info['dimensions'])
            
            # 创建包围盒的8个顶点（局部坐标）
            w, h, d = dimensions
            bbox_corners = np.array([
                [-w/2, -h/2, -d/2],
                [+w/2, -h/2, -d/2],
                [+w/2, +h/2, -d/2],
                [-w/2, +h/2, -d/2],
                [-w/2, -h/2, +d/2],
                [+w/2, -h/2, +d/2],
                [+w/2, +h/2, +d/2],
                [-w/2, +h/2, +d/2],
            ])
            
            # 应用变换矩阵到世界坐标
            corners_homogeneous = np.hstack([bbox_corners, np.ones((8, 1))])
            world_corners = (relative_matrix @ corners_homogeneous.T).T[:, :3]
            all_roi_points.extend(world_corners)
            
        except (KeyError, ValueError) as e:
            print(f"    ⚠️ 处理ROI '{roi_name}' 时出错: {e}")
            continue
    
    if not all_roi_points:
        print("    ⚠️ 无有效的ROI包围盒，返回视锥切割结果")
        return source_pcd_frustum
    
    # 计算所有ROI点的总包围盒
    all_roi_points = np.array(all_roi_points)
    min_bound = np.min(all_roi_points, axis=0)
    max_bound = np.max(all_roi_points, axis=0)
    
    # 扩展包围盒边界以容忍对齐误差
    expansion = 0.1  # 10cm的扩展边界
    min_bound -= expansion
    max_bound += expansion
    
    # 创建包围盒并裁剪点云
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
    source_pcd_roi = source_pcd_aligned.crop(bbox)
    
    # 如果应用了变换，需要将结果变换回原坐标系
    if transform_hint is not None:
        try:
            source_pcd_roi.transform(transform_hint)
        except:
            print("    ⚠️ 变换回原坐标系失败")
    
    print(f"    > 统一ROI二次切割完成: {len(source_pcd_roi.points)}/{len(source_pcd_frustum.points)} 个点"
          f" ({100.0 * len(source_pcd_roi.points) / len(source_pcd_frustum.points):.1f}%)")
    
    return source_pcd_roi
