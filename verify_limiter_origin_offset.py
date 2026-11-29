#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
限位器CAD模型局部原点偏差验证脚本

验证假设：限位器CAD模型的局部原点与语义中心不一致，
导致所有限位器配准结果都朝同一方向偏移。
"""

import json
import numpy as np
import open3d as o3d
from pathlib import Path
from src.config import DATA_DIR
from src.utils.file_utils import read_point_cloud
import copy

# 配置路径
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / 'models'

# 文件路径
CAD_MODEL_PATH = DATA_DIR / '斜T梁CAD.ply'
BBOX_CONFIG_PATH = MODELS_DIR / 'CAD_bounding_boxes.json'

def load_cad_model():
    """加载斜T梁CAD模型"""
    print(f"加载CAD模型: {CAD_MODEL_PATH}")
    pcd = read_point_cloud(str(CAD_MODEL_PATH))
    if not pcd.has_points():
        raise ValueError(f"CAD模型文件为空: {CAD_MODEL_PATH}")
    
    # 设置CAD模型颜色为灰色
    pcd.paint_uniform_color([0.7, 0.7, 0.7])
    print(f"CAD模型点数: {len(pcd.points)}")
    return pcd

def create_mock_limiter_cad(dimensions, origin_offset):
    """
    创建模拟的限位器CAD模型
    
    Args:
        dimensions: [width, height, depth] 限位器尺寸
        origin_offset: [dx, dy, dz] 局部原点相对于几何中心的偏移
    
    Returns:
        o3d.geometry.PointCloud: 限位器点云模型
    """
    # 创建基础立方体网格
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=dimensions[0], 
        height=dimensions[1], 
        depth=dimensions[2]
    )
    
    # 关键：不将中心移到原点，而是根据origin_offset调整
    # 正常情况下应该是 mesh.translate(-dimensions / 2.0)
    # 但现在模拟CAD模型原点不在中心的情况
    mesh.translate(-dimensions / 2.0 + np.array(origin_offset))
    
    # 转换为点云并添加一些细节点
    limiter_pcd = mesh.sample_points_uniformly(number_of_points=1000)
    
    # 添加一些特征点模拟螺栓、边缘等细节
    # 在原点附近添加一些点，模拟CAD模型原点处的特征
    origin_points = np.random.normal(0, 0.01, (50, 3))  # 原点附近的小cluster
    corner_points = np.array([origin_offset]) + np.random.normal(0, 0.005, (20, 3))  # 角点处的细节
    
    # 合并所有点
    all_points = np.vstack([
        np.asarray(limiter_pcd.points),
        origin_points,
        corner_points
    ])
    
    # 创建最终的点云
    final_pcd = o3d.geometry.PointCloud()
    final_pcd.points = o3d.utility.Vector3dVector(all_points)
    
    # 设置颜色为橙色，表示这是限位器
    final_pcd.paint_uniform_color([1.0, 0.5, 0.0])
    
    return final_pcd

def create_bbox_visualization(bbox_config_path):
    """创建语义边界框的可视化（绿色线框）"""
    with open(bbox_config_path, "r", encoding="utf-8") as f:
        bboxes_data = json.load(f)
    
    bbox_meshes = []
    print(f"\n创建语义边界框可视化:")
    
    for i, (bbox_name, bbox_info) in enumerate(bboxes_data.items()):
        relative_matrix = np.array(bbox_info["relative_matrix"], dtype=float)
        dimensions = np.array(bbox_info["dimensions"], dtype=float)
        
        # 创建立方体网格（语义中心）
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=dimensions[0], 
            height=dimensions[1], 
            depth=dimensions[2]
        )
        
        # 将立方体中心移到原点，这是正确的语义中心
        mesh.translate(-dimensions / 2.0)
        
        # 应用相对变换矩阵
        mesh.transform(relative_matrix)
        
        # 创建线框版本（绿色表示语义中心边界框）
        wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
        wireframe.paint_uniform_color([0.0, 1.0, 0.0])  # 绿色
        
        bbox_meshes.append(wireframe)
        
        center = relative_matrix[:3, 3]
        print(f"  {bbox_name}: 语义中心=({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    
    return bbox_meshes

def test_origin_offset_hypothesis(origin_offset):
    """
    测试限位器原点偏移假设
    
    Args:
        origin_offset: [dx, dy, dz] 模拟的局部原点偏移
    """
    print("=" * 70)
    print(f"测试限位器局部原点偏移: {origin_offset}")
    print("=" * 70)
    
    # 加载数据
    cad_model = load_cad_model()
    bbox_meshes = create_bbox_visualization(BBOX_CONFIG_PATH)
    
    # 加载边界框数据
    with open(BBOX_CONFIG_PATH, "r", encoding="utf-8") as f:
        bboxes_data = json.load(f)
    
    # 为每个边界框创建对应的"错误放置"的限位器
    limiter_meshes_wrong = []
    limiter_meshes_correct = []
    
    print(f"\n使用局部原点偏移 {origin_offset} 创建限位器模型:")
    
    for i, (bbox_name, bbox_info) in enumerate(bboxes_data.items()):
        relative_matrix = np.array(bbox_info["relative_matrix"], dtype=float)
        dimensions = np.array(bbox_info["dimensions"], dtype=float)
        
        # 创建模拟的限位器CAD模型（带有原点偏移）
        limiter_cad = create_mock_limiter_cad(dimensions, origin_offset)
        
        # 错误的方法：直接用T_bbox变换限位器（当前可能的实现方式）
        limiter_wrong = copy.deepcopy(limiter_cad)
        limiter_wrong.transform(relative_matrix)
        limiter_wrong.paint_uniform_color([1.0, 0.0, 0.0])  # 红色表示错误位置
        limiter_meshes_wrong.append(limiter_wrong)
        
        # 正确的方法：先补偿原点偏移，再应用T_bbox
        compensation_matrix = np.eye(4)
        compensation_matrix[:3, 3] = -np.array(origin_offset)  # 补偿偏移
        
        limiter_correct = copy.deepcopy(limiter_cad)
        limiter_correct.transform(compensation_matrix)  # 先补偿
        limiter_correct.transform(relative_matrix)      # 再应用位姿
        limiter_correct.paint_uniform_color([0.0, 0.0, 1.0])  # 蓝色表示正确位置
        limiter_meshes_correct.append(limiter_correct)
        
        # 打印偏移量
        center = relative_matrix[:3, 3]
        actual_center_wrong = center + relative_matrix[:3, :3] @ np.array(origin_offset)
        print(f"  {bbox_name}:")
        print(f"    语义中心: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
        print(f"    错误位置: ({actual_center_wrong[0]:.3f}, {actual_center_wrong[1]:.3f}, {actual_center_wrong[2]:.3f})")
        print(f"    偏移向量: ({actual_center_wrong[0]-center[0]:.3f}, {actual_center_wrong[1]-center[1]:.3f}, {actual_center_wrong[2]-center[2]:.3f})")
    
    return cad_model, bbox_meshes, limiter_meshes_wrong, limiter_meshes_correct

def visualize_comparison(cad_model, bbox_meshes, limiter_meshes_wrong, limiter_meshes_correct, offset_description):
    """可视化对比结果"""
    print(f"\n" + "=" * 70)
    print("可视化说明:")
    print("- 灰色点云: 斜T梁CAD模型")
    print("- 绿色线框: 语义边界框（正确的限位器中心位置）")
    print("- 红色点云: 错误放置的限位器（直接用T_bbox变换）")
    print("- 蓝色点云: 正确放置的限位器（补偿偏移后变换）")
    print("- 鼠标操作: 左键旋转, 滚轮缩放, 右键平移")
    print("=" * 70)
    
    # 创建坐标系
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    
    # 创建可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=f"限位器原点偏移验证 - 偏移: {offset_description}",
        width=1400, 
        height=900
    )
    
    # 添加几何体
    vis.add_geometry(cad_model)
    vis.add_geometry(coord_frame)
    
    # 添加语义边界框（绿色）
    for bbox_mesh in bbox_meshes:
        vis.add_geometry(bbox_mesh)
    
    # 添加错误位置的限位器（红色）
    for limiter in limiter_meshes_wrong:
        vis.add_geometry(limiter)
    
    # 添加正确位置的限位器（蓝色）
    for limiter in limiter_meshes_correct:
        vis.add_geometry(limiter)
    
    # 设置渲染选项
    render_option = vis.get_render_option()
    render_option.show_coordinate_frame = True
    render_option.background_color = np.array([0.1, 0.1, 0.1])
    render_option.point_size = 3.0
    
    # 运行可视化
    vis.run()
    vis.destroy_window()

def main():
    """主函数"""
    print("限位器CAD模型局部原点偏差验证工具")
    print("=" * 70)
    print("此工具用于验证假设：限位器CAD模型的局部原点与语义中心不一致，")
    print("导致所有限位器配准结果都朝同一方向偏移。")
    print("=" * 70)
    
    # 测试几种不同的偏移情况
    test_cases = [
        ([0.05, 0.0, 0.0], "X方向+5cm偏移"),
        ([0.0, 0.05, 0.0], "Y方向+5cm偏移"), 
        ([0.0, 0.0, 0.05], "Z方向+5cm偏移"),
        ([0.03, 0.03, 0.0], "XY对角+3cm偏移"),
        ([-0.04, 0.02, 0.03], "复合偏移"),
        ([0.0, 0.0, 0.0], "无偏移（对照组）")
    ]
    
    for i, (offset, description) in enumerate(test_cases, 1):
        print(f"\n{'='*20} 测试用例 {i}: {description} {'='*20}")
        
        try:
            cad_model, bbox_meshes, wrong_limiters, correct_limiters = test_origin_offset_hypothesis(offset)
            
            print(f"\n按回车键查看 '{description}' 的可视化结果...")
            input()
            
            visualize_comparison(cad_model, bbox_meshes, wrong_limiters, correct_limiters, description)
            
            if i < len(test_cases):
                print(f"\n测试用例 {i} 完成。按回车键继续下一个测试用例...")
                input()
            
        except Exception as e:
            print(f"测试用例 {i} 失败: {e}")
            continue
    
    print("\n" + "=" * 70)
    print("验证总结:")
    print("如果你观察到红色限位器（错误位置）相对于绿色边界框有系统性偏移，")
    print("而蓝色限位器（正确位置）与绿色边界框对齐良好，")
    print("则证实了限位器CAD模型局部原点偏移的假设。")
    print("\n解决方案：")
    print("1. 测量实际限位器CAD模型的原点偏移量")
    print("2. 在代码中添加补偿矩阵 ΔT_model")
    print("3. 修改初始化：T_init = T_bbox @ T_compensation")
    print("=" * 70)

if __name__ == "__main__":
    main()
