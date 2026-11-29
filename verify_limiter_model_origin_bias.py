#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
限位器CAD模型局部原点偏差验证脚本（针对斜T梁数据集）

验证假设：
限位器CAD模型的局部原点与bbox定义的语义中心不一致，
导致在斜T梁数据集中所有限位器配准结果都朝同一方向偏移。

测试思路：
1. 读取斜T梁CAD.ply作为目标梁模型
2. 读取CAD_bounding_boxes.json中的bbox信息
3. 创建模拟限位器CAD模型（带不同局部原点偏移）
4. 直接用T_bbox变换限位器（不走ICP）
5. 可视化对比：语义中心 vs 实际模型位置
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

# 关键文件路径（按用户要求，不要搞错文件）
CAD_MODEL_PATH = DATA_DIR / '斜T梁CAD.ply'              # 斜T梁CAD模型
BBOX_CONFIG_PATH = MODELS_DIR / 'CAD_bounding_boxes.json'  # 边界框配置
YOLO_MODEL_PATH = MODELS_DIR / 'best_second.pt'            # YOLO模型（本脚本中用作参考）

def load_beam_cad_model():
    """加载斜T梁CAD模型"""
    print(f"🔄 加载斜T梁CAD模型: {CAD_MODEL_PATH}")
    
    if not CAD_MODEL_PATH.exists():
        raise FileNotFoundError(f"斜T梁CAD模型文件不存在: {CAD_MODEL_PATH}")
        
    beam_model = read_point_cloud(str(CAD_MODEL_PATH))
    if not beam_model.has_points():
        raise ValueError(f"斜T梁CAD模型文件为空")
    
    # 设置梁模型颜色为灰色
    beam_model.paint_uniform_color([0.7, 0.7, 0.7])
    print(f"✅ 斜T梁CAD模型点数: {len(beam_model.points)}")
    return beam_model

def load_bbox_configuration():
    """加载CAD_bounding_boxes.json配置"""
    print(f"🔄 加载边界框配置: {BBOX_CONFIG_PATH}")
    
    if not BBOX_CONFIG_PATH.exists():
        raise FileNotFoundError(f"边界框配置文件不存在: {BBOX_CONFIG_PATH}")
        
    with open(BBOX_CONFIG_PATH, "r", encoding="utf-8") as f:
        bbox_data = json.load(f)
    
    print(f"✅ 加载了 {len(bbox_data)} 个边界框配置")
    for bbox_name, bbox_info in bbox_data.items():
        center = np.array(bbox_info["relative_matrix"])[:3, 3]
        dims = bbox_info["dimensions"]
        print(f"   {bbox_name}: 中心=({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}), 尺寸=({dims[0]:.3f}, {dims[1]:.3f}, {dims[2]:.3f})")
    
    return bbox_data

def create_mock_limiter_cad_model(dimensions, local_origin_offset):
    """
    创建模拟的限位器CAD模型，模拟局部原点偏移问题
    
    Args:
        dimensions: [width, height, depth] 限位器的3D尺寸
        local_origin_offset: [dx, dy, dz] 模型局部原点相对于几何中心的偏移
        
    Returns:
        o3d.geometry.PointCloud: 模拟的限位器点云模型
    """
    print(f"   🔧 创建模拟限位器: 尺寸{dimensions}, 原点偏移{local_origin_offset}")
    
    # 创建基础立方体网格
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=dimensions[0], 
        height=dimensions[1], 
        depth=dimensions[2]
    )
    
    # 关键：模拟CAD模型原点不在几何中心的情况
    # 正常情况下应该: mesh.translate(-dimensions / 2.0)  # 中心移到原点
    # 但现在模拟原点偏移: 
    mesh.translate(-dimensions / 2.0 + np.array(local_origin_offset))
    
    # 转换为点云并增加细节
    limiter_pcd = mesh.sample_points_uniformly(number_of_points=800)
    
    # 在局部原点处添加特征点（模拟螺栓、安装孔等CAD特征）
    origin_features = np.random.normal(0, 0.005, (50, 3))  # 原点附近的特征
    
    # 在几何中心附近添加一些点（模拟实际的限位器主体）
    geometric_center = -np.array(local_origin_offset)
    center_features = geometric_center + np.random.normal(0, 0.01, (50, 3))
    
    # 合并所有点
    all_points = np.vstack([
        np.asarray(limiter_pcd.points),
        origin_features,
        center_features
    ])
    
    # 创建最终的限位器点云
    final_limiter = o3d.geometry.PointCloud()
    final_limiter.points = o3d.utility.Vector3dVector(all_points)
    
    return final_limiter

def create_semantic_bbox_visualization(bbox_data):
    """创建语义边界框的可视化（绿色线框，表示正确的语义中心位置）"""
    bbox_wireframes = []
    
    print("🎨 创建语义边界框可视化（绿色线框）:")
    
    for bbox_name, bbox_info in bbox_data.items():
        relative_matrix = np.array(bbox_info["relative_matrix"], dtype=float)
        dimensions = np.array(bbox_info["dimensions"], dtype=float)
        
        # 创建立方体（语义中心版本）
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=dimensions[0], 
            height=dimensions[1], 
            depth=dimensions[2]
        )
        
        # 将立方体中心移到原点（这是正确的语义中心处理）
        mesh.translate(-dimensions / 2.0)
        
        # 应用relative_matrix变换
        mesh.transform(relative_matrix)
        
        # 创建绿色线框（表示语义边界框）
        wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
        wireframe.paint_uniform_color([0.0, 1.0, 0.0])  # 绿色：正确的语义中心
        
        bbox_wireframes.append(wireframe)
        
        center = relative_matrix[:3, 3]
        print(f"   ✅ {bbox_name}: 语义中心 = ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    
    return bbox_wireframes

def test_limiter_origin_offset_hypothesis(bbox_data, local_origin_offset, offset_description):
    """
    测试限位器局部原点偏移假设
    
    Args:
        bbox_data: 边界框配置数据
        local_origin_offset: [dx, dy, dz] 测试的局部原点偏移量
        offset_description: 偏移的描述文字
    """
    print(f"\n{'='*80}")
    print(f"🧪 测试用例: {offset_description}")
    print(f"   局部原点偏移: {local_origin_offset}")
    print(f"{'='*80}")
    
    # 存储不同处理方法的限位器
    wrong_positioned_limiters = []    # 错误位置（直接用T_bbox）
    correct_positioned_limiters = []  # 正确位置（补偿偏移后）
    
    print("🔄 为每个边界框创建限位器实例...")
    
    for i, (bbox_name, bbox_info) in enumerate(bbox_data.items()):
        relative_matrix = np.array(bbox_info["relative_matrix"], dtype=float)
        dimensions = np.array(bbox_info["dimensions"], dtype=float)
        
        # 创建带有局部原点偏移的模拟限位器CAD
        limiter_cad = create_mock_limiter_cad_model(dimensions, local_origin_offset)
        
        # === 方法1：错误的处理方式 ===
        # 直接用T_bbox作为限位器的世界位姿（当前可能的实现）
        limiter_wrong = copy.deepcopy(limiter_cad)
        # T_init = T_bbox  # 这是问题所在！
        limiter_wrong.transform(relative_matrix)
        limiter_wrong.paint_uniform_color([1.0, 0.0, 0.0])  # 红色：错误位置
        wrong_positioned_limiters.append(limiter_wrong)
        
        # === 方法2：正确的处理方式 ===
        # 先补偿局部原点偏移，再应用T_bbox
        compensation_matrix = np.eye(4)
        compensation_matrix[:3, 3] = -np.array(local_origin_offset)  # ΔT_model 补偿矩阵
        
        limiter_correct = copy.deepcopy(limiter_cad)
        limiter_correct.transform(compensation_matrix)  # 先补偿原点偏移
        limiter_correct.transform(relative_matrix)      # 再应用语义位姿
        limiter_correct.paint_uniform_color([0.0, 0.0, 1.0])  # 蓝色：正确位置
        correct_positioned_limiters.append(limiter_correct)
        
        # 计算偏移量
        semantic_center = relative_matrix[:3, 3]
        # 错误位置的实际中心 = 语义中心 + 旋转后的原点偏移
        actual_center_wrong = semantic_center + relative_matrix[:3, :3] @ np.array(local_origin_offset)
        offset_vector = actual_center_wrong - semantic_center
        
        print(f"   📍 {bbox_name}:")
        print(f"      语义中心: ({semantic_center[0]:7.3f}, {semantic_center[1]:7.3f}, {semantic_center[2]:7.3f})")
        print(f"      错误位置: ({actual_center_wrong[0]:7.3f}, {actual_center_wrong[1]:7.3f}, {actual_center_wrong[2]:7.3f})")
        print(f"      偏移向量: ({offset_vector[0]:+7.3f}, {offset_vector[1]:+7.3f}, {offset_vector[2]:+7.3f})")
    
    return wrong_positioned_limiters, correct_positioned_limiters

def visualize_origin_offset_comparison(beam_model, bbox_wireframes, wrong_limiters, correct_limiters, offset_description):
    """可视化限位器原点偏移对比"""
    
    print(f"\n{'='*80}")
    print("🎨 可视化说明：")
    print("   🔸 灰色点云：斜T梁CAD模型")
    print("   🔸 绿色线框：语义边界框（正确的限位器中心位置）")
    print("   🔸 红色点云：错误放置的限位器（直接用T_bbox，存在原点偏移问题）")
    print("   🔸 蓝色点云：正确放置的限位器（补偿原点偏移后的正确位置）")
    print("   🔸 鼠标操作：左键旋转，滚轮缩放，右键平移，按Q退出")
    print(f"{'='*80}")
    
    # 创建坐标系
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    
    # 创建可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=f"限位器原点偏移验证 - {offset_description}",
        width=1400, 
        height=900
    )
    
    # 添加几何体
    # 1. 添加斜T梁CAD模型
    vis.add_geometry(beam_model)
    
    # 2. 添加坐标系
    vis.add_geometry(coord_frame)
    
    # 3. 添加语义边界框（绿色线框）
    for bbox_wireframe in bbox_wireframes:
        vis.add_geometry(bbox_wireframe)
    
    # 4. 添加错误位置的限位器（红色）
    for wrong_limiter in wrong_limiters:
        vis.add_geometry(wrong_limiter)
    
    # 5. 添加正确位置的限位器（蓝色）
    for correct_limiter in correct_limiters:
        vis.add_geometry(correct_limiter)
    
    # 设置渲染选项
    render_option = vis.get_render_option()
    render_option.show_coordinate_frame = True
    render_option.background_color = np.array([0.1, 0.1, 0.1])  # 深灰色背景
    render_option.point_size = 3.0
    
    # 运行可视化
    vis.run()
    vis.destroy_window()

def main():
    """主函数：执行完整的限位器原点偏移验证"""
    print("="*80)
    print("🔍 限位器CAD模型局部原点偏差验证工具（针对斜T梁数据集）")
    print("="*80)
    print("📝 验证假设：限位器CAD模型的局部原点与语义中心不一致，")
    print("             导致所有限位器配准结果都朝同一方向偏移。")
    print("📁 测试文件：")
    print(f"   - 斜T梁CAD: {CAD_MODEL_PATH.name}")
    print(f"   - 边界框配置: {BBOX_CONFIG_PATH.name}")
    print(f"   - YOLO模型: {YOLO_MODEL_PATH.name} (参考)")
    print("="*80)
    
    try:
        # 1. 加载必要数据
        print("📂 第1步：加载数据文件")
        beam_model = load_beam_cad_model()
        bbox_data = load_bbox_configuration()
        
        # 检查YOLO模型文件存在性（仅作验证）
        if YOLO_MODEL_PATH.exists():
            print(f"✅ YOLO模型文件存在: {YOLO_MODEL_PATH}")
        else:
            print(f"⚠️  YOLO模型文件不存在: {YOLO_MODEL_PATH}")
        
        # 2. 创建语义边界框可视化
        print(f"\n📐 第2步：创建语义边界框可视化")
        bbox_wireframes = create_semantic_bbox_visualization(bbox_data)
        
        # 3. 测试不同的原点偏移情况
        print(f"\n🧪 第3步：测试不同的局部原点偏移情况")
        
        # 定义测试用例（基于常见的CAD模型原点偏移模式）
        test_cases = [
            ([0.0, 0.0, 0.0], "无偏移（对照组）"),
            ([0.05, 0.0, 0.0], "X方向+5cm偏移（常见：模型原点在一侧）"),
            ([0.0, 0.05, 0.0], "Y方向+5cm偏移（常见：模型原点在前面）"),
            ([0.0, 0.0, 0.05], "Z方向+5cm偏移（常见：模型原点在底面）"),
            ([0.04, 0.04, 0.0], "XY对角+4cm偏移（常见：模型原点在角落）"),
            ([-0.03, 0.02, 0.04], "复合偏移（常见：复杂CAD模型）"),
            ([0.0, 0.0, -0.05], "Z方向-5cm偏移（常见：模型原点在顶面）"),
        ]
        
        for i, (offset, description) in enumerate(test_cases, 1):
            print(f"\n{'-'*60}")
            print(f"🧪 测试用例 {i}/{len(test_cases)}: {description}")
            print(f"{'-'*60}")
            
            # 执行测试
            wrong_limiters, correct_limiters = test_limiter_origin_offset_hypothesis(
                bbox_data, offset, description
            )
            
            # 询问是否查看可视化
            print(f"\n⏸️  按回车键查看 '{description}' 的可视化结果...")
            input()
            
            # 可视化对比
            visualize_origin_offset_comparison(
                beam_model, bbox_wireframes, wrong_limiters, correct_limiters, description
            )
            
            if i < len(test_cases):
                print(f"\n✅ 测试用例 {i} 完成。按回车键继续下一个测试用例...")
                input()
        
        # 4. 生成验证总结
        print(f"\n{'='*80}")
        print("📊 验证总结")
        print(f"{'='*80}")
        print("🔍 观察要点：")
        print("   1. 红色限位器（错误位置）相对于绿色边界框是否有一致的偏移？")
        print("   2. 蓝色限位器（正确位置）是否与绿色边界框对齐良好？")
        print("   3. 如果存在系统性偏移模式，则证实了原点偏移假设。")
        print()
        print("💡 解决方案：")
        print("   1. 测量实际限位器CAD模型的局部原点偏移量 ΔT_model")
        print("   2. 在配准初始化代码中添加补偿：")
        print("      T_init = T_bbox @ T_compensation")
        print("      其中 T_compensation 用于将模型原点移到语义中心")
        print("   3. 或者修改CAD模型，使其原点位于几何中心")
        print()
        print("📝 下一步调试建议：")
        print("   1. 检查实际限位器检测和配准代码中的初始化逻辑")
        print("   2. 对比 ruben_ALL 数据集（成功）与斜T梁数据集（失败）的差异")
        print("   3. 验证YOLO检测框的准确性和一致性")
        print(f"{'='*80}")
        
    except Exception as e:
        print(f"❌ 验证过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    main()
