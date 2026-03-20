#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速验证修复方案是否生效
"""

import sys
from pathlib import Path

# 添加src路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

def test_fix_is_active():
    """快速测试修复方案是否激活"""
    print("="*60)
    print("🔍 快速验证修复方案是否生效")
    print("="*60)
    
    try:
        # 测试导入修复版配置
        from src import config_fix
        print(f"✅ config_fix 导入成功")
        print(f"   LOCAL_ORIGIN_OFFSET: {config_fix.LOCAL_ORIGIN_OFFSET}")
        print(f"   ENABLE_LOCAL_ORIGIN_COMPENSATION: {config_fix.ENABLE_LOCAL_ORIGIN_COMPENSATION}")
        
        # 测试导入修复版pipeline
        from src.pipeline import pipeline_fix
        print(f"✅ pipeline_fix 导入成功")
        
        # 测试main.py是否使用修复版
        with open('src/main.py', 'r', encoding='utf-8') as f:
            main_content = f.read()
        
        if 'pipeline_fix' in main_content:
            print(f"✅ main.py 已使用修复版pipeline")
        else:
            print(f"❌ main.py 仍使用原始pipeline")
            return False
            
        # 测试bbox修复函数
        print("\n🔧 测试包围盒修复函数...")
        meshes = pipeline_fix._build_bbox_meshes_fixed()
        
        if meshes:
            first_center = meshes[0].get_center()
            print(f"✅ 修复版bbox中心: ({first_center[0]:.3f}, {first_center[1]:.3f}, {first_center[2]:.3f})")
            
            # 与期待值对比
            expected_z = 0.271  # 原始0.157 + 偏移0.114
            if abs(first_center[2] - expected_z) < 0.01:
                print(f"✅ Z轴偏移补偿正确! (期望: {expected_z:.3f}, 实际: {first_center[2]:.3f})")
                print("\n🎉 修复方案完全生效！")
                return True
            else:
                print(f"⚠️ Z轴偏移异常 (期望: {expected_z:.3f}, 实际: {first_center[2]:.3f})")
        else:
            print(f"❌ 无法创建修复版bbox")
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False
    
    return False

def suggest_further_adjustments():
    """如果还有偏差，建议进一步调整"""
    print("\n" + "="*60)
    print("🔧 如果仍有偏差，尝试以下调整:")
    print("="*60)
    print("1. 微调偏移量:")
    print("   编辑 src/config_fix.py 中的 LOCAL_ORIGIN_OFFSET")
    print("   当前: np.array([0.0, 0.0, 0.114])")
    print("   尝试: np.array([0.0, 0.0, 0.120]) # +6mm")
    print("   尝试: np.array([0.0, 0.0, 0.108]) # -6mm")
    
    print("\n2. 添加XY方向偏移:")
    print("   尝试: np.array([0.05, 0.0, 0.114]) # X+5cm")
    print("   尝试: np.array([0.0, 0.05, 0.114]) # Y+5cm")
    
    print("\n3. 启用详细调试:")
    print("   在 src/config_fix.py 中:")
    print("   DEBUG_ORIGIN_OFFSET = True")
    
    print("\n4. 运行可视化验证:")
    print("   python verify_limiter_origin_offset.py")

def main():
    if test_fix_is_active():
        print(f"\n💡 现在可以运行你的数据集测试:")
        print(f"   python -m src.main")
        print(f"\n   修复后的配准精度应该显著提升！")
    else:
        print(f"\n⚠️ 修复方案未完全生效，请检查配置")
    
    suggest_further_adjustments()

if __name__ == "__main__":
    main()
