#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
精确分析CAD_bounding_boxes.json数据，找出精确偏移量
"""

import json
import numpy as np
from pathlib import Path

def analyze_bbox_precision():
    """分析bbox定义的精确模式"""
    print("="*80)
    print("🔬 精确分析 CAD_bounding_boxes.json 数据模式")
    print("="*80)
    
    bbox_file = Path("models/CAD_bounding_boxes.json")
    with open(bbox_file, "r", encoding="utf-8") as f:
        bbox_data = json.load(f)
    
    positions = []
    dimensions_list = []
    
    print(f"\n📊 详细数据分析:")
    print(f"{'名称':<15} {'X位置':<12} {'Y位置':<12} {'Z位置':<12} {'尺寸'}")
    print("-" * 80)
    
    for name, bbox_info in bbox_data.items():
        matrix = bbox_info["relative_matrix"]
        dims = bbox_info["dimensions"]
        
        pos_x = matrix[0][3]
        pos_y = matrix[1][3] 
        pos_z = matrix[2][3]
        
        positions.append([pos_x, pos_y, pos_z])
        dimensions_list.append(dims)
        
        print(f"{name:<15} {pos_x:<12.6f} {pos_y:<12.6f} {pos_z:<12.6f} {dims[0]:.6f}")
    
    positions = np.array(positions)
    dimensions_list = np.array(dimensions_list)
    
    print(f"\n🔍 统计分析:")
    print(f"X 范围: {positions[:, 0].min():.6f} ~ {positions[:, 0].max():.6f}")
    print(f"Y 范围: {positions[:, 1].min():.6f} ~ {positions[:, 1].max():.6f}")  
    print(f"Z 范围: {positions[:, 2].min():.6f} ~ {positions[:, 2].max():.6f}")
    
    print(f"\nX 方差: {positions[:, 0].var():.8f}")
    print(f"Y 方差: {positions[:, 1].var():.8f}")
    print(f"Z 方差: {positions[:, 2].var():.8f}")
    
    # 检查Z坐标的一致性
    z_values = positions[:, 2]
    z_unique = np.unique(z_values)
    print(f"\n💡 Z坐标一致性分析:")
    print(f"Z坐标唯一值数量: {len(z_unique)}")
    if len(z_unique) == 1:
        z_pos = z_unique[0]
        dim_z = dimensions_list[0][2]  # 所有dimensions相同
        
        print(f"✅ 所有Z坐标相同: {z_pos:.10f}")
        print(f"✅ 所有Z尺寸相同: {dim_z:.10f}")
        print(f"✅ Z尺寸的一半: {dim_z/2:.10f}")
        
        # 分析可能的原点位置
        print(f"\n🎯 可能的原点位置分析:")
        print(f"1. 如果原点在底面，几何中心Z = {z_pos:.6f} + {dim_z/2:.6f} = {z_pos + dim_z/2:.6f}")
        print(f"2. 如果原点在顶面，几何中心Z = {z_pos:.6f} - {dim_z/2:.6f} = {z_pos - dim_z/2:.6f}")
        print(f"3. 如果原点在中心，几何中心Z = {z_pos:.6f} (无需偏移)")
        
        # 与当前偏移量对比
        current_offset = 0.114
        calculated_offset = dim_z / 2
        
        print(f"\n🔧 偏移量对比:")
        print(f"当前使用偏移量: {current_offset:.6f}")
        print(f"精确计算偏移量: {calculated_offset:.10f}")
        print(f"误差: {abs(current_offset - calculated_offset):.10f}")
        
        if abs(current_offset - calculated_offset) > 0.001:
            print(f"⚠️ 偏移量需要更精确!")
            print(f"建议修改为: LOCAL_ORIGIN_OFFSET = np.array([0.0, 0.0, {calculated_offset:.10f}])")
    
    # 分析XY方向的模式
    print(f"\n📐 XY方向模式分析:")
    
    # Y坐标分析
    y_values = positions[:, 1]
    y_positive = y_values[y_values > 0]
    y_negative = y_values[y_values < 0]
    y_near_zero = y_values[np.abs(y_values) < 0.01]
    
    print(f"Y > 0 的值: {y_positive}")
    print(f"Y < 0 的值: {y_negative}")
    print(f"Y ≈ 0 的值: {y_near_zero}")
    
    # 检查是否有小的系统性偏移
    if len(y_near_zero) > 0:
        avg_near_zero = np.mean(y_near_zero)
        if abs(avg_near_zero) > 1e-6:
            print(f"💡 发现微小Y偏移: {avg_near_zero:.10f}")
    
    # X坐标分析
    x_values = positions[:, 0]
    print(f"X坐标标准差: {x_values.std():.6f}")
    print(f"X坐标中位数: {np.median(x_values):.6f}")
    
    # 建议偏移量
    print(f"\n💡 精确偏移量建议:")
    
    # Z方向精确偏移
    z_exact_offset = calculated_offset
    print(f"Z方向: {z_exact_offset:.10f} (精确值)")
    
    # 检查是否需要XY微调
    y_micro_offset = 0.0
    if len(y_near_zero) > 0:
        y_micro_offset = np.mean(y_near_zero)
    
    x_micro_offset = 0.0  # X方向变化较大，可能不需要系统性偏移
    
    print(f"X方向: {x_micro_offset:.10f}")
    print(f"Y方向: {y_micro_offset:.10f}")
    
    print(f"\n🔧 建议的配置:")
    print(f"LOCAL_ORIGIN_OFFSET = np.array([{x_micro_offset:.10f}, {y_micro_offset:.10f}, {z_exact_offset:.10f}])")
    
    return z_exact_offset, x_micro_offset, y_micro_offset

def compare_with_ruben_success():
    """分析为什么ruben数据集成功"""
    print(f"\n" + "="*80)
    print("🤔 分析 ruben_ALL 成功 vs 斜T梁 失败的原因")
    print("="*80)
    
    print(f"可能的解释:")
    print(f"1. ruben数据集的bbox定义恰好与限位器CAD原点一致")
    print(f"2. 斜T梁数据集的bbox定义基于不同的标准")
    print(f"3. 两个数据集使用了不同的限位器模型或坐标系")
    print(f"4. 斜T梁的relative_matrix定义更加精确，暴露了原点偏移问题")
    
    print(f"\n💡 验证方法:")
    print(f"1. 运行修复版本，观察配准改善程度")
    print(f"2. 如果还有'一点点'偏差，使用上面的精确偏移量")
    print(f"3. 考虑微调XY方向偏移")

if __name__ == "__main__":
    z_offset, x_offset, y_offset = analyze_bbox_precision()
    compare_with_ruben_success()
    
    print(f"\n" + "="*80)
    print(f"🎯 下一步行动建议:")
    print(f"="*80)
    print(f"1. 更新 src/config_fix.py 使用精确偏移量")
    print(f"2. 重新测试斜T梁数据集")
    print(f"3. 如果还有偏差，逐步微调偏移量")
    print(f"4. 对比修复前后的IoU提升")
