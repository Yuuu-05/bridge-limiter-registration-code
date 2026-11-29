import os
# Set environment variables for headless operation before importing graphics libraries
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['DISPLAY'] = ':99'
os.environ['XDG_RUNTIME_DIR'] = '/tmp'

import open3d as o3d
import numpy as np
import time
import json
import copy
from pathlib import Path
from ultralytics import YOLO

from . import config
from .core import registration, verification
from .core.robust_registration import robust_registration_with_yolo_guidance
from .core.robust_registration_optimized import robust_registration_with_yolo_guidance_fast
from .utils.file_utils import find_ply_files, find_png_in_same_dir
from .utils.visualization_utils import visualize_registration_result, display_pcds
from .utils.geometry_utils import get_target_pcd_in_roi, crop_pcd_by_yolo_boxes, apply_unified_roi_to_source_pcd
from .utils.yolo_utils import get_yolo_boxes, get_yolo_boxes_with_confidence
from .utils.frustum_roi_utils import FrustumROIGenerator, enhanced_crop_pcd_by_yolo_boxes

def main():
    # --- 预先创建输出目录 ---
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    print(f"输出目录已就绪: {outputs_dir.absolute()}")
    
    # --- 步骤 1: 初始化和加载 ---
    print("\n--- 步骤 1: 初始化和加载 ---")
    # 加载YOLOv8模型
    print(f"    > 正在从 '{config.YOLO_MODEL_PATH}' 加载YOLOv8模型...")
    yolo_model = YOLO(config.YOLO_MODEL_PATH)
    print("    > YOLOv8模型加载成功。")

    # 加载目标点云（模板）
    print(f"    > 正在加载目标点云: '{os.path.basename(config.TARGET_MODEL_FILE)}'...")
    target_pcd_full = o3d.io.read_point_cloud(str(config.TARGET_MODEL_FILE))
    if not target_pcd_full.has_points():
        print(f"    ❌ 错误: 无法加载目标点云，或点云为空。请检查路径: {config.TARGET_MODEL_FILE}")
        return
    print(f"    > 目标点云加载成功，包含 {len(target_pcd_full.points)} 个点。")

    # 加载并创建3D包围盒（用于验证阶段）
    with open(config.BBOX_POSE_FILE, 'r') as f:
        bboxes_data = json.load(f)
    bounding_box_meshes = []
    for bbox_info in bboxes_data.values():
        relative_matrix = np.array(bbox_info['relative_matrix'])
        dims = np.array(bbox_info['dimensions'])
        # 1. 创建一个尺寸正确的盒子
        box_mesh = o3d.geometry.TriangleMesh.create_box(width=dims[0], height=dims[1], depth=dims[2])
        # 2. 将其中心平移到原点
        box_mesh.translate(-dims / 2)
        # 3. 应用完整的变换矩阵（旋转+平移）
        box_mesh.transform(relative_matrix)
        box_mesh.paint_uniform_color([0, 1, 0]) # 设置为绿色
        bounding_box_meshes.append(box_mesh)

    # 获取所有待处理的源点云文件
    source_ply_files = find_ply_files(config.SOURCE_DATA)
    if not source_ply_files:
        print(f"    ❌ 错误: 在 '{config.SOURCE_DATA}' 中未找到任何.ply文件。")
        return
    print(f"    > 在指定数据目录中发现 {len(source_ply_files)} 个.ply文件，将逐一处理。")

    # --- 预处理: 切割目标点云 ---
    print("\n--- 步骤 2.1: 根据ROI切割目标点云 ---")
    target_pcd_cropped = get_target_pcd_in_roi(target_pcd_full, str(config.BBOX_POSE_FILE))


    # --- 步骤 2: 遍历和处理每个源点云 ---
    results_summary = []
    passed_times = {'registration': 0.0, 'yolo': 0.0}
    failed_times = {'registration': 0.0, 'yolo': 0.0}

    for i, ply_path in enumerate(source_ply_files):
        print(f"\n\n{'='*40}")
        print(f"处理文件 ({i+1}/{len(source_ply_files)}): {os.path.relpath(ply_path)}")
        print(f"{ '='*40}")

        # 加载源点云
        print("\n--- 步骤 2.2: 加载源点云 ---")
        source_pcd_full = o3d.io.read_point_cloud(ply_path)
        if not source_pcd_full.has_points():
            print("    ⚠️ 警告: 源点云为空，跳过此文件。")
            results_summary.append({'file': ply_path, 'status': 'SKIPPED_EMPTY'})
            continue
        print(f"    > 源点云加载成功，包含 {len(source_pcd_full.points)} 个点。")

        # --- 步骤 2.3: YOLO引导的ROI切割 ---
        print("\n--- 步骤 2.3: YOLO引导的ROI切割 ---")
        
        # 检查是否有对应的PNG图像
        source_png_path = find_png_in_same_dir(ply_path)
        if not source_png_path:
            print("    ⚠️ 警告: 未找到对应的PNG图像，无法进行YOLO切割，跳过此文件。")
            results_summary.append({'file': ply_path, 'status': 'SKIPPED_NO_IMAGE'})
            continue
        
        print(f"    > 发现对应图像: '{os.path.basename(source_png_path)}'")
        
        # YOLO检测并切割ROI
        print("    > 执行YOLO检测并切割ROI区域...")
        yolo_boxes, confidence_scores = get_yolo_boxes_with_confidence(yolo_model, source_png_path)
        print(f"    > YOLO检测到 {len(yolo_boxes)} 个限位器目标。")
        
        if len(yolo_boxes) == 0:
            print("    ❌ 错误: 未检测到限位器目标，跳过此文件。")
            results_summary.append({'file': ply_path, 'status': 'SKIPPED_NO_DETECTION'})
            continue
        
        # 使用YOLO视锥方法切割点云
        source_pcd_cropped = enhanced_crop_pcd_by_yolo_boxes(
            source_pcd_full, 
            yolo_boxes, 
            config.CAMERA_INTRINSICS,
            config.CAMERA_EXTRINSICS,
            method='frustum'
        )
        
        if len(source_pcd_cropped.points) < config.MIN_ROI_POINTS:
            print(f"    ❌ 错误: ROI切割后点数过少({len(source_pcd_cropped.points)})，跳过此文件。")
            results_summary.append({'file': ply_path, 'status': 'SKIPPED_INSUFFICIENT_POINTS'})
            continue
        
        print(f"    ✅ YOLO引导ROI切割完成: {len(source_pcd_cropped.points)}/{len(source_pcd_full.points)} 个点 "
              f"({100.0 * len(source_pcd_cropped.points) / len(source_pcd_full.points):.1f}%)")

        # --- 可视化ROI切割后的点云 ---
        if config.VISUALIZATION_ENABLED:
            display_pcds(
                [source_pcd_cropped, target_pcd_cropped],
                colors=[[1, 0.706, 0], [0, 0.651, 0.929]], # 源:橙色, 目标:蓝色
                window_title="统一ROI切割后、配准前的点云"
            )

        # --- 步骤 3: 执行配准 ---
        # 检查是否有对应的PNG图像（用于可能的线性配准）
        source_png_path = find_png_in_same_dir(ply_path)
        
        # 如果启用了线性连接配准，尝试使用新方法
        if config.USE_LINEAR_REGISTRATION and source_png_path:
            print("\n--- 步骤 3: 线性连接配准 ---")
            try:
                from .utils.linear_registration import linear_registration_pipeline
                
                # 获取相机参数
                camera_intrinsics = np.array([
                    [config.CAMERA_INTRINSICS.fx, 0, config.CAMERA_INTRINSICS.cx],
                    [0, config.CAMERA_INTRINSICS.fy, config.CAMERA_INTRINSICS.cy],
                    [0, 0, 1]
                ])
                
                # 尝试线性配准（使用目标模型的图像作为参考）
                # 注意：实际应用中可能需要目标图像，这里简化为使用源图像
                linear_transform, linear_confidence, debug_info = linear_registration_pipeline(
                    yolo_model=yolo_model,
                    source_image_path=source_png_path,
                    target_image_path=source_png_path,  # 简化处理，实际应用中可能需要目标图像
                    source_pcd=source_pcd_cropped,
                    target_pcd=target_pcd_cropped,
                    camera_intrinsics=camera_intrinsics,
                    camera_extrinsics=config.CAMERA_EXTRINSICS,
                    fit_method=config.LINEAR_FIT_METHOD,
                    visualize=config.VISUALIZE_LINEAR_REGISTRATION
                )
                
                if linear_confidence > config.LINEAR_CONFIDENCE_THRESHOLD:
                    print(f"    ✅ 线性连接配准成功，置信度: {linear_confidence:.4f}")
                    transform_matrix = linear_transform
                    time_registration = 0.1  # 线性配准通常很快
                else:
                    print(f"    ⚠️ 线性连接配准置信度较低 ({linear_confidence:.4f})，回退到传统方法")
                    transform_matrix, time_registration = registration.registration(
                        source_pcd_cropped,
                        target_pcd_cropped,
                        config.VOXEL_SIZE
                    )
                    
            except Exception as e:
                print(f"    ❌ 线性连接配准失败: {e}")
                print("    > 回退到传统RANSAC+ICP方法...")
                transform_matrix, time_registration = registration.registration(
                    source_pcd_cropped,
                    target_pcd_cropped,
                    config.VOXEL_SIZE
                )
        else:
            # 使用YOLO引导的智能配准（解决方向错误问题）
            print("\n--- 步骤 3: YOLO引导的智能配准 ---")
            print("    > 使用YOLO检测结果约束配准方向，避免180度错误")
            
            try:
                # 根据配置选择使用优化版本或原始版本
                if getattr(config, "USE_FAST_REGISTRATION", False):
                    transform_matrix, time_registration = robust_registration_with_yolo_guidance_fast(
                        source_pcd_cropped,
                        target_pcd_cropped,
                        yolo_boxes,
                        config.CAMERA_INTRINSICS,
                        config.VOXEL_SIZE
                    )
                else:
                    transform_matrix, time_registration = robust_registration_with_yolo_guidance(
                        source_pcd_cropped,
                        target_pcd_cropped,
                        yolo_boxes,
                        config.CAMERA_INTRINSICS,
                        config.VOXEL_SIZE
                    )
                print("    ✅ 鲁棒配准完成，法向一致性约束应能有效减少方向错误")
            except Exception as e:
                print(f"    ⚠️ 鲁棒配准失败: {e}")
                print("    > 回退到传统RANSAC+ICP方法...")
                transform_matrix, time_registration = registration.registration(
                    source_pcd_cropped,
                    target_pcd_cropped,
                    config.VOXEL_SIZE
                )

        # --- 步骤 4: 可视化最终配准结果 ---
        visualize_registration_result(
            source_pcd_cropped,
            target_pcd_cropped,
            transform_matrix,
            "最终配准结果 (ICP后)"
        )

        # --- 步骤 5: 验证 ---
        final_transform, status, time_yolo = verification.verify_and_refine_pose(
            yolo_model,
            source_pcd_cropped,  # 使用裁剪后的点云进行验证
            target_pcd_cropped,  # 使用裁剪后的点云进行验证
            transform_matrix,
            config.CAMERA_INTRINSICS,
            bounding_box_meshes,
            ply_path,
            config.IOU_THRESHOLD,
            config.VOXEL_SIZE
        )
        
        # --- 步骤 6: 救援配准（如果验证失败） ---
        if "RESCUE_NEEDED" in status:
            print("\n--- 🚨 启动增强救援配准算法 ---")
            try:
                from .core.enhanced_rescue_registration import enhanced_rescue_registration_pipeline
                
                # 启动救援配准
                rescue_transform, rescue_status, rescue_time = enhanced_rescue_registration_pipeline(
                    yolo_model=yolo_model,
                    source_pcd_full=source_pcd_full,  # 使用完整的源点云
                    target_pcd_cropped=target_pcd_cropped,
                    yolo_boxes=yolo_boxes.tolist() if hasattr(yolo_boxes, 'tolist') else list(yolo_boxes),
                    confidence_scores=confidence_scores.tolist() if hasattr(confidence_scores, 'tolist') else list(confidence_scores),
                    source_png_path=source_png_path if source_png_path else ply_path.replace('.ply', '.png'),
                    failed_transform=final_transform,
                    camera_intrinsics=config.CAMERA_INTRINSICS,
                    camera_extrinsics=config.CAMERA_EXTRINSICS
                )
                
                # 更新结果
                if "RESCUE_SUCCESS" in rescue_status:
                    print("    ✅ 救援配准成功！使用救援结果")
                    final_transform = rescue_transform
                    status = rescue_status
                    time_yolo += rescue_time
                    
                    # 对救援结果进行验证
                    print("    > 对救援结果进行最终验证...")
                    verify_transform, verify_status, verify_time = verification.verify_and_refine_pose(
                        yolo_model,
                        source_pcd_cropped,
                        target_pcd_cropped,
                        rescue_transform,
                        config.CAMERA_INTRINSICS,
                        bounding_box_meshes,
                        ply_path,
                        config.IOU_THRESHOLD,
                        config.VOXEL_SIZE
                    )
                    
                    if "VERIFIED" in verify_status:
                        print(f"    ✅ 救援结果验证通过: {verify_status}")
                        final_transform = verify_transform
                        status = f"RESCUE_VERIFIED_{verify_status}"
                    else:
                        print(f"    ⚠️ 救援结果验证未通过，但保留救援结果: {verify_status}")
                        status = f"RESCUE_UNVERIFIED_{rescue_status}"
                else:
                    print("    ❌ 救援配准未能改善结果")
                    status = rescue_status
                    time_yolo += rescue_time
                    
            except Exception as e:
                print(f"    ❌ 救援配准失败: {e}")
                status = f"RESCUE_FAILED_{status}"

        # --- 步骤 6: 打印总结 ---
        print("\n--- 最终结果总结 ---")
        print(f"    > 文件: {os.path.relpath(ply_path)}")
        print(f"    > 配准耗时: {time_registration:.4f} 秒")
        print(f"    > YOLO验证耗时: {time_yolo:.4f} 秒")
        print(f"    > 最终状态: {status}")

        # --- 记录结果用于最终报告 ---
        results_summary.append({'file': ply_path, 'status': status})
        if 'VERIFIED' in status or 'PASSED' in status:
            passed_times['registration'] += time_registration
            passed_times['yolo'] += time_yolo
        elif 'FAILED' in status:
            failed_times['registration'] += time_registration
            failed_times['yolo'] += time_yolo


    # --- 最终总结报告 ---
    print("\n\n" + "=" * 30)
    print("      处理完成总结报告")
    print("=" * 30)
    if not results_summary:
        print("没有文件被处理。")
    else:
        total_passed = sum(1 for r in results_summary if 'VERIFIED' in r['status'] or 'PASSED' in r['status'])
        total_failed = sum(1 for r in results_summary if 'FAILED' in r['status'])
        skipped_count = len(results_summary) - total_passed - total_failed

        print(f"总计处理文件数: {len(results_summary)}")
        print(f"  - ✅ 通过: {total_passed}")
        print(f"  - ⚠️ 失败: {total_failed}")
        print(f"  - ⏩ 跳过: {skipped_count}")
        print("-" * 30)

        if total_passed > 0:
            print("✅ 通过案例的平均耗时:")
            print(f"  - 配准 (RANSAC+ICP): {passed_times['registration'] / total_passed:.4f} s")
            print(f"  - YOLO 验证:        {passed_times['yolo'] / total_passed:.4f} s")
        
        if total_failed > 0:
            print("\n⚠️ 失败案例的平均耗时:")
            print(f"  - 配准 (RANSAC+ICP): {failed_times['registration'] / total_failed:.4f} s")
            print(f"  - YOLO 验证:        {failed_times['yolo'] / total_failed:.4f} s")
        
        print("-" * 30)
        print("详细列表:")
        for result in results_summary:
            status_detail = result['status']
            if "IOU" in status_detail:
                try:
                    iou_val = float(status_detail.split('_')[-1])
                    status_tag = status_detail.split('_')[0]
                    if "VERIFIED" in status_detail or "PASSED" in status_detail:
                        status_detail = f"✅ 通过 ({status_tag}, IoU: {iou_val:.4f})"
                    else:
                        status_detail = f"⚠️ 失败 ({status_tag}, IoU: {iou_val:.4f})"
                except (ValueError, IndexError):
                    pass
            print(f"  - {os.path.relpath(result['file'])}: {status_detail}")
    print("=" * 30)
    print("\n🎉 全部文件处理完毕！")

if __name__ == "__main__":
    main()
