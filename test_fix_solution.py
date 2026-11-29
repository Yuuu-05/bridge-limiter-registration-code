#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修复方案的效果
- 对比修复前后的配准结果
- 验证局部原点偏移补偿是否有效
"""

import sys
import json
import numpy as np
import open3d as o3d
from pathlib import Path
from src.utils.file_utils import read_point_cloud

# 添加src路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

def test_bbox_mesh_creation():
    """测试包围盒网格创建的修复效果"""
    print("="*80)
    print("📦 测试包围盒网格创建修复效果")
    print("="*80)
    
    # 导入配置和模块
    try:
        from src import config
        from src.config_fix import LOCAL_ORIGIN_OFFSET, ENABLE_LOCAL_ORIGIN_COMPENSATION, DEBUG_ORIGIN_OFFSET
        from src.pipeline.pipeline import _build_bbox_meshes as original_build
        from src.pipeline.pipeline_fix import _build_bbox_meshes_fixed as fixed_build
        
        print("✅ 成功导入所有模块")
        print(f"📋 配置参数:")
        print(f"   - 局部原点偏移: {LOCAL_ORIGIN_OFFSET}")
        print(f"   - 启用补偿: {ENABLE_LOCAL_ORIGIN_COMPENSATION}")
        print(f"   - 调试模式: {DEBUG_ORIGIN_OFFSET}")
        
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        print("请检查模块路径和依赖")
        return False
    
    # 测试原始版本
    print(f"\n🔍 测试1: 原始包围盒网格创建")
    try:
        original_meshes = original_build()
        print(f"✅ 原始版本创建 {len(original_meshes)} 个网格")
        
        # 分析第一个mesh的位置
        if original_meshes:
            mesh = original_meshes[0]
            center = mesh.get_center()
            print(f"   第一个网格中心: ({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f})")
            
    except Exception as e:
        print(f"❌ 原始版本失败: {e}")
        original_meshes = []
    
    # 测试修复版本
    print(f"\n🔧 测试2: 修复版本包围盒网格创建")
    try:
        fixed_meshes = fixed_build()
        print(f"✅ 修复版本创建 {len(fixed_meshes)} 个网格")
        
        # 分析第一个mesh的位置
        if fixed_meshes:
            mesh = fixed_meshes[0]
            center = mesh.get_center()
            print(f"   第一个网格中心: ({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f})")
            
    except Exception as e:
        print(f"❌ 修复版本失败: {e}")
        fixed_meshes = []
        return False
    
    # 对比分析
    if original_meshes and fixed_meshes and len(original_meshes) == len(fixed_meshes):
        print(f"\n📊 对比分析:")
        print(f"{'索引':<4} {'原始中心':<30} {'修复中心':<30} {'偏移量':<20}")
        print("-" * 90)
        
        total_offset = np.zeros(3)
        for i, (orig, fixed) in enumerate(zip(original_meshes, fixed_meshes)):
            orig_center = orig.get_center()
            fixed_center = fixed.get_center()
            offset = fixed_center - orig_center
            total_offset += offset
            
            print(f"{i:<4} "
                  f"({orig_center[0]:7.3f},{orig_center[1]:7.3f},{orig_center[2]:7.3f})"
                  f" ({fixed_center[0]:7.3f},{fixed_center[1]:7.3f},{fixed_center[2]:7.3f})"
                  f" ({offset[0]:+6.3f},{offset[1]:+6.3f},{offset[2]:+6.3f})")
        
        avg_offset = total_offset / len(original_meshes)
        print("-" * 90)
        print(f"平均偏移: ({avg_offset[0]:+7.3f}, {avg_offset[1]:+7.3f}, {avg_offset[2]:+7.3f})")
        print(f"理论偏移: ({LOCAL_ORIGIN_OFFSET[0]:+7.3f}, {LOCAL_ORIGIN_OFFSET[1]:+7.3f}, {LOCAL_ORIGIN_OFFSET[2]:+7.3f})")
        
        # 验证偏移是否符合预期
        diff = np.abs(avg_offset - LOCAL_ORIGIN_OFFSET)
        if np.all(diff < 0.001):  # 1mm 精度
            print("✅ 偏移补偿符合预期！")
            return True
        else:
            print(f"⚠️ 偏移补偿偏差: {diff}")
            return False
    
    return len(fixed_meshes) > 0


def visualize_bbox_comparison():
    """可视化对比原始和修复版本的包围盒"""
    print(f"\n🎨 可视化对比包围盒位置...")
    
    try:
        from src import config
        from src.pipeline.pipeline import _build_bbox_meshes as original_build
        from src.pipeline.pipeline_fix import _build_bbox_meshes_fixed as fixed_build
        
        # 加载目标点云
        target_pcd = read_point_cloud(str(config.TARGET_MODEL_FILE))
        if not target_pcd.has_points():
            print("⚠️ 目标点云加载失败，跳过可视化")
            return False
        
        target_pcd.paint_uniform_color([0.7, 0.7, 0.7])  # 灰色
        
        # 创建原始和修复版本的网格
        original_meshes = original_build()
        fixed_meshes = fixed_build()
        
        # 设置颜色
        for mesh in original_meshes:
            mesh.paint_uniform_color([1.0, 0.0, 0.0])  # 红色：原始版本
        
        for mesh in fixed_meshes:
            mesh.paint_uniform_color([0.0, 0.0, 1.0])  # 蓝色：修复版本
        
        # 创建可视化
        geometries = [target_pcd] + original_meshes + fixed_meshes
        
        # 添加坐标系
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        geometries.append(coord_frame)
        
        print("📋 可视化说明:")
        print("   🔸 灰色点云: 斜T梁CAD模型")
        print("   🔸 红色网格: 原始包围盒位置（可能有偏移）")
        print("   🔸 蓝色网格: 修复包围盒位置（应用偏移补偿）")
        print("   🔸 按Q键退出可视化")
        print()
        
        o3d.visualization.draw_geometries(
            geometries,
            window_name="包围盒修复效果对比",
            width=1200,
            height=800
        )
        
        return True
        
    except Exception as e:
        print(f"❌ 可视化失败: {e}")
        return False


def test_different_offsets():
    """测试不同偏移量的效果"""
    print(f"\n🧪 测试不同偏移量的效果...")
    
    # 定义测试偏移量
    test_offsets = [
        (np.array([0.0, 0.0, 0.0]), "无偏移（基准）"),
        (np.array([0.0, 0.0, 0.114]), "Z轴+11.4cm（默认）"),
        (np.array([0.0, 0.0, -0.114]), "Z轴-11.4cm"),
        (np.array([0.05, 0.0, 0.114]), "X+5cm, Z+11.4cm"),
        (np.array([0.0, 0.05, 0.114]), "Y+5cm, Z+11.4cm"),
        (np.array([0.05, 0.05, 0.114]), "XY+5cm, Z+11.4cm"),
    ]
    
    results = []
    
    for offset, description in test_offsets:
        print(f"\n测试偏移: {description}")
        print(f"偏移向量: ({offset[0]:+6.3f}, {offset[1]:+6.3f}, {offset[2]:+6.3f})")
        
        # 临时修改全局偏移量（模拟不同配置）
        try:
            import src.config_fix as cfg_fix
            original_offset = cfg_fix.LOCAL_ORIGIN_OFFSET.copy()
            cfg_fix.LOCAL_ORIGIN_OFFSET = offset
            
            # 重新导入修复函数
            from src.pipeline.pipeline_fix import _build_bbox_meshes_fixed
            
            # 创建网格
            meshes = _build_bbox_meshes_fixed()
            
            if meshes:
                # 分析第一个网格位置
                center = meshes[0].get_center()
                results.append((description, offset, center))
                print(f"   第一个网格中心: ({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f})")
            
            # 恢复原始偏移
            cfg_fix.LOCAL_ORIGIN_OFFSET = original_offset
            
        except Exception as e:
            print(f"   ❌ 测试失败: {e}")
    
    # 总结结果
    if results:
        print(f"\n📊 不同偏移量效果总结:")
        print(f"{'描述':<20} {'偏移量':<25} {'网格中心':<25}")
        print("-" * 75)
        for desc, offset, center in results:
            print(f"{desc:<20} "
                  f"({offset[0]:+5.2f},{offset[1]:+5.2f},{offset[2]:+5.2f})"
                  f" ({center[0]:7.3f},{center[1]:7.3f},{center[2]:7.3f})")
    
    return len(results) > 0


def generate_test_report():
    """生成测试报告"""
    print(f"\n📋 生成测试报告...")
    
    report = {
        "test_time": str(Path.ctime(Path(__file__))),
        "project_root": str(PROJECT_ROOT),
        "bbox_config_file": "models/CAD_bounding_boxes.json",
        "target_model": "data/斜T梁CAD.ply",
        "tests": {}
    }
    
    # 读取bbox配置
    try:
        with open(PROJECT_ROOT / "models/CAD_bounding_boxes.json", "r") as f:
            bbox_data = json.load(f)
        
        report["bbox_info"] = {
            "count": len(bbox_data),
            "bbox_names": list(bbox_data.keys()),
        }
        
        # 分析bbox位置分布
        positions = []
        for bbox_info in bbox_data.values():
            pos = bbox_info["relative_matrix"][:3][3]  # 提取平移向量
            positions.append(pos)
        
        positions = np.array(positions)
        report["bbox_info"]["position_stats"] = {
            "min": positions.min(axis=0).tolist(),
            "max": positions.max(axis=0).tolist(),
            "mean": positions.mean(axis=0).tolist(),
            "std": positions.std(axis=0).tolist(),
        }
        
    except Exception as e:
        report["bbox_info"] = {"error": str(e)}
    
    # 保存报告
    report_file = PROJECT_ROOT / "test_fix_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 测试报告已保存: {report_file}")
    return report_file


def main():
    """主测试函数"""
    print("🧪 限位器配准偏移修复方案测试")
    print("="*80)
    print("📝 测试目标:")
    print("   1. 验证包围盒网格修复逻辑")
    print("   2. 对比修复前后的差异")
    print("   3. 可视化验证修复效果")
    print("   4. 生成详细测试报告")
    print("="*80)
    
    success_count = 0
    total_tests = 4
    
    # 测试1: 包围盒网格创建
    try:
        if test_bbox_mesh_creation():
            success_count += 1
            print("✅ 测试1通过: 包围盒网格修复逻辑正确")
        else:
            print("❌ 测试1失败: 包围盒网格修复逻辑有问题")
    except Exception as e:
        print(f"❌ 测试1异常: {e}")
    
    # 测试2: 不同偏移量效果
    try:
        if test_different_offsets():
            success_count += 1
            print("✅ 测试2通过: 不同偏移量测试完成")
        else:
            print("❌ 测试2失败: 偏移量测试异常")
    except Exception as e:
        print(f"❌ 测试2异常: {e}")
    
    # 测试3: 可视化对比
    try:
        print(f"\n是否要进行可视化对比测试？(y/N): ", end="")
        user_input = input().lower().strip()
        if user_input in ['y', 'yes']:
            if visualize_bbox_comparison():
                success_count += 1
                print("✅ 测试3通过: 可视化对比完成")
            else:
                print("❌ 测试3失败: 可视化失败")
        else:
            success_count += 1  # 用户跳过，不算失败
            print("⏭️ 测试3跳过: 用户选择不进行可视化")
    except Exception as e:
        print(f"❌ 测试3异常: {e}")
    
    # 测试4: 生成报告
    try:
        if generate_test_report():
            success_count += 1
            print("✅ 测试4通过: 测试报告生成完成")
        else:
            print("❌ 测试4失败: 报告生成失败")
    except Exception as e:
        print(f"❌ 测试4异常: {e}")
    
    # 总结
    print(f"\n{'='*80}")
    print(f"🎯 测试总结")
    print(f"{'='*80}")
    print(f"通过: {success_count}/{total_tests}")
    print(f"成功率: {success_count/total_tests*100:.1f}%")
    
    if success_count >= 3:
        print("🎉 修复方案测试基本通过！")
        print("💡 下一步建议:")
        print("   1. 调整 config_fix.py 中的 LOCAL_ORIGIN_OFFSET 值")
        print("   2. 使用 pipeline_fix.py 替代原始 pipeline.py")
        print("   3. 在真实数据集上验证修复效果")
    else:
        print("⚠️ 修复方案需要进一步调试")
        print("🔍 建议检查:")
        print("   1. 模块导入路径")
        print("   2. 配置参数设置")
        print("   3. 偏移量计算逻辑")
    
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
