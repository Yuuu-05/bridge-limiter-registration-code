#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CAD模型和边界框可视化脚本
用于检查限位器位置是否正确对齐
"""

import json
import numpy as np
import open3d as o3d
from pathlib import Path
from src.config import DATA_DIR
from src.utils.file_utils import read_point_cloud

# 配置路径
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / 'models'

# 文件路径
CAD_MODEL_PATH = DATA_DIR / '斜T梁CAD.ply'
BBOX_CONFIG_PATH = MODELS_DIR / 'CAD_bounding_boxes.json'
BBOX_CONFIG_ALT_PATH = MODELS_DIR / 'relative_bbox_poses_and_dims_删上面背面模型.json'

def load_cad_model():
    """加载CAD模型"""
    print(f"加载CAD模型: {CAD_MODEL_PATH}")
    pcd = read_point_cloud(str(CAD_MODEL_PATH))
    if not pcd.has_points():
        raise ValueError(f"CAD模型文件为空: {CAD_MODEL_PATH}")
    
    # 设置CAD模型颜色为灰色
    pcd.paint_uniform_color([0.7, 0.7, 0.7])
    print(f"CAD模型点数: {len(pcd.points)}")
    return pcd

def create_bbox_meshes(bbox_config_path):
    """根据边界框配置创建3D网格"""
    print(f"加载边界框配置: {bbox_config_path}")
    
    with open(bbox_config_path, "r", encoding="utf-8") as f:
        bboxes_data = json.load(f)
    
    meshes = []
    colors = [
        [1.0, 0.0, 0.0],  # 红色
        [0.0, 1.0, 0.0],  # 绿色
        [0.0, 0.0, 1.0],  # 蓝色
        [1.0, 1.0, 0.0],  # 黄色
        [1.0, 0.0, 1.0],  # 品红
        [0.0, 1.0, 1.0],  # 青色
        [1.0, 0.5, 0.0],  # 橙色
        [0.5, 0.0, 1.0],  # 紫色
        [0.0, 0.5, 0.0],  # 深绿
        [0.5, 0.5, 0.5],  # 灰色
    ]
    
    print(f"创建 {len(bboxes_data)} 个边界框:")
    for i, (bbox_name, bbox_info) in enumerate(bboxes_data.items()):
        relative_matrix = np.array(bbox_info["relative_matrix"], dtype=float)
        dimensions = np.array(bbox_info["dimensions"], dtype=float)
        
        # 创建立方体网格
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=dimensions[0], 
            height=dimensions[1], 
            depth=dimensions[2]
        )
        
        # 将立方体中心移到原点
        mesh.translate(-dimensions / 2.0)
        
        # 应用相对变换矩阵
        mesh.transform(relative_matrix)
        
        # 设置颜色
        color = colors[i % len(colors)]
        mesh.paint_uniform_color(color)
        
        # 创建线框版本以便更好地观察
        wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
        wireframe.paint_uniform_color(color)
        
        meshes.extend([mesh, wireframe])
        
        # 打印边界框信息
        center = relative_matrix[:3, 3]
        print(f"  {bbox_name}: 中心=({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}), "
              f"尺寸=({dimensions[0]:.3f}, {dimensions[1]:.3f}, {dimensions[2]:.3f})")
    
    return meshes

def create_coordinate_frame(size=0.5):
    """创建坐标系"""
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    return frame

def visualize_cad_and_bbox(use_alt_bbox=False):
    """可视化CAD模型和边界框"""
    print("=" * 60)
    print("CAD模型和边界框可视化")
    print("=" * 60)
    
    # 选择边界框配置文件
    bbox_path = BBOX_CONFIG_ALT_PATH if use_alt_bbox else BBOX_CONFIG_PATH
    config_name = "删上面背面模型" if use_alt_bbox else "CAD_bounding_boxes"
    print(f"使用配置: {config_name}")
    
    try:
        # 加载数据
        cad_model = load_cad_model()
        bbox_meshes = create_bbox_meshes(bbox_path)
        coord_frame = create_coordinate_frame()
        
        # 计算边界框用于视图设置
        bbox = cad_model.get_axis_aligned_bounding_box()
        print(f"CAD模型边界框: min=({bbox.min_bound}), max=({bbox.max_bound})")
        
        print("\n" + "=" * 60)
        print("可视化说明:")
        print("- 灰色点云: CAD模型")
        print("- 彩色立方体: 限位器边界框 (实体+线框)")
        print("- RGB坐标轴: 世界坐标系")
        print("- 鼠标操作: 左键旋转, 滚轮缩放, 右键平移")
        print("- 按 'Q' 或关闭窗口退出")
        print("=" * 60)
        
        # 创建可视化窗口
        vis = o3d.visualization.Visualizer()
        vis.create_window(
            window_name=f"CAD模型 + 边界框可视化 ({config_name})",
            width=1200, 
            height=800
        )
        
        # 添加几何体
        vis.add_geometry(cad_model)
        vis.add_geometry(coord_frame)
        for mesh in bbox_meshes:
            vis.add_geometry(mesh)
        
        # 设置渲染选项
        render_option = vis.get_render_option()
        render_option.show_coordinate_frame = True
        render_option.background_color = np.array([0.1, 0.1, 0.1])  # 深灰色背景
        render_option.point_size = 2.0
        
        # 运行可视化
        vis.run()
        vis.destroy_window()
        
    except Exception as e:
        print(f"错误: {e}")
        return False
    
    return True

def main():
    """主函数"""
    print("CAD模型和边界框对齐检查工具")
    print("=" * 60)
    
    while True:
        print("\n请选择要使用的边界框配置:")
        print("1. CAD_bounding_boxes.json (当前配置)")
        print("2. relative_bbox_poses_and_dims_删上面背面模型.json (替代配置)")
        print("3. 对比两个配置")
        print("4. 退出")
        
        choice = input("请输入选项 (1-4): ").strip()
        
        if choice == "1":
            visualize_cad_and_bbox(use_alt_bbox=False)
        elif choice == "2":
            visualize_cad_and_bbox(use_alt_bbox=True)
        elif choice == "3":
            print("\n首先显示CAD配置:")
            visualize_cad_and_bbox(use_alt_bbox=False)
            print("\n然后显示替代配置:")
            visualize_cad_and_bbox(use_alt_bbox=True)
        elif choice == "4":
            print("退出程序")
            break
        else:
            print("无效选项，请重试")

if __name__ == "__main__":
    main()
