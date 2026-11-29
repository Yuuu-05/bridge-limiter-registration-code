import open3d as o3d
import numpy as np
import copy
import cv2
import os
from pathlib import Path
from .. import config


def ensure_outputs_dir():
    """确保outputs文件夹存在"""
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    return outputs_dir


def visualize_registration_result(source, target, transformation, window_title="配准结果"):
    if not config.VISUALIZATION_ENABLED:
        print(f"\n--- [跳过可视化]: {window_title} ---")
        # 保存截图而不是显示
        source_temp = copy.deepcopy(source)
        target_temp = copy.deepcopy(target)
        source_temp.paint_uniform_color([1, 0.706, 0])  # 橙
        target_temp.paint_uniform_color([0, 0.651, 0.929]) # 蓝
        source_temp.transform(transformation)
        
        # 保存点云可视化为图片
        outputs_dir = ensure_outputs_dir()
        save_pointcloud_image([source_temp, target_temp], 
                            outputs_dir / f"{window_title.replace(' ', '_')}.png")
        return

    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])  # 橙
    target_temp.paint_uniform_color([0, 0.651, 0.929]) # 蓝
    source_temp.transform(transformation)

    o3d.visualization.draw_geometries([source_temp, target_temp], window_name=window_title)


def display_pcds(pcds, colors=None, window_title="点云查看器"):
    if not config.VISUALIZATION_ENABLED:
        print(f"\n--- [跳过可视化]: {window_title} ---")
        # 保存截图而不是显示
        outputs_dir = ensure_outputs_dir()
        save_pointcloud_image(pcds, 
                            outputs_dir / f"{window_title.replace(' ', '_').replace(':', '_')}.png",
                            colors)
        return
    
    display_list = []
    default_colors = [[1, 0.706, 0], [0, 0.651, 0.929], [0, 1, 0], [1, 0, 0]]

    for i, pcd in enumerate(pcds):
        pcd_temp = copy.deepcopy(pcd)
        if colors:
            pcd_temp.paint_uniform_color(colors[i % len(colors)])
        else:
            pcd_temp.paint_uniform_color(default_colors[i % len(default_colors)])
        display_list.append(pcd_temp)

    o3d.visualization.draw_geometries(display_list, window_name=window_title)


def save_pointcloud_image(pcds, filename, colors=None):
    """保存点云的渲染图像"""
    try:
        display_list = []
        default_colors = [[1, 0.706, 0], [0, 0.651, 0.929], [0, 1, 0], [1, 0, 0]]

        for i, pcd in enumerate(pcds):
            pcd_temp = copy.deepcopy(pcd)
            if colors:
                pcd_temp.paint_uniform_color(colors[i % len(colors)])
            else:
                pcd_temp.paint_uniform_color(default_colors[i % len(default_colors)])
            display_list.append(pcd_temp)

        # 使用offscreen渲染保存图片
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1920, height=1080)
        
        for geom in display_list:
            vis.add_geometry(geom)
        
        # 调整视角
        ctr = vis.get_view_control()
        ctr.set_front([0.0, 0.0, -1.0])
        ctr.set_lookat([0.0, 0.0, 0.0])
        ctr.set_up([0.0, -1.0, 0.0])
        ctr.set_zoom(0.8)
        
        # 渲染并保存
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(filename))
        vis.destroy_window()
        
        print(f"    > 图像已保存: {filename}")
        
    except Exception as e:
        print(f"    ⚠️ 保存图像失败: {e}")
        # 简化版本：直接保存空图像
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.text(0.5, 0.5, f'点云可视化\n({len(pcds)} 个点云)', 
                   ha='center', va='center', fontsize=16)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    > 备用图像已保存: {filename}")
        except:
            pass


def show_key_intermediate_images(target_shaded, source_shaded, boxes_2d=None, save_prefix="intermediate"):
    if not config.VISUALIZATION_ENABLED:
        print("\n--- [跳过可视化]: 中间图像 ---")
        # 保存图像而不是显示
        outputs_dir = ensure_outputs_dir()
        save_intermediate_images(target_shaded, source_shaded, boxes_2d, outputs_dir, save_prefix)
        return

    def draw_boxes(image, boxes, color=(0, 255, 0)):
        if boxes is None or len(boxes) == 0:
            return image
        vis_img = image.copy()
        if len(vis_img.shape) == 2:
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_GRAY2BGR)
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
        return vis_img

    target_with_boxes = draw_boxes(target_shaded, boxes_2d, color=(0, 255, 0)) # 绿
    source_with_boxes = draw_boxes(source_shaded, boxes_2d, color=(255, 0, 0)) # 蓝

    cv2.imshow("Target shaded + boxes", target_with_boxes)
    cv2.imshow("Source shaded + boxes", source_with_boxes)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_intermediate_images(target_shaded, source_shaded, boxes_2d, outputs_dir, save_prefix):
    """保存中间结果图像"""
    def draw_boxes(image, boxes, color=(0, 255, 0)):
        if boxes is None or len(boxes) == 0:
            return image
        vis_img = image.copy()
        if len(vis_img.shape) == 2:
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_GRAY2BGR)
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
        return vis_img

    try:
        target_with_boxes = draw_boxes(target_shaded, boxes_2d, color=(0, 255, 0)) # 绿
        source_with_boxes = draw_boxes(source_shaded, boxes_2d, color=(255, 0, 0)) # 蓝

        target_path = outputs_dir / f"{save_prefix}_target_shaded_boxes.png"
        source_path = outputs_dir / f"{save_prefix}_source_shaded_boxes.png"
        
        cv2.imwrite(str(target_path), target_with_boxes)
        cv2.imwrite(str(source_path), source_with_boxes)
        
        print(f"    > 图像已保存: {target_path}")
        print(f"    > 图像已保存: {source_path}")
        
    except Exception as e:
        print(f"    ⚠️ 保存中间图像失败: {e}")
