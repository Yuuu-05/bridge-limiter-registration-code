#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试bbox配置文件匹配问题
验证斜T梁应该使用哪个配置文件
"""

import sys
from pathlib import Path

# 添加src路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

def test_bbox_config_match():
    """测试两种bbox配置文件在斜T梁上的匹配效果"""
    print("🔍 测试bbox配置文件匹配问题")
    print("="*80)
    
    # 修改配置文件，测试使用正确的bbox配置
    import src.config as config
    
    print("📋 当前配置:")
    print(f"   目标模型: {config.TARGET_MODEL_FILE.name}")
    print(f"   bbox配置: {config.BBOX_POSE_FILE.name}")
    
    # 备份原始配置
    original_bbox_file = config.BBOX_POSE_FILE
    alternative_bbox_file = config.MODELS_DIR / 'relative_bbox_poses_and_dims_删上面背面模型.json'
    
    print(f"\n🧪 测试方案:")
    print(f"   方案1: {original_bbox_file.name} (当前)")
    print(f"   方案2: {alternative_bbox_file.name} (备选)")
    
    if not alternative_bbox_file.exists():
        print(f"❌ 备选配置文件不存在: {alternative_bbox_file}")
        return False
    
    # 读取并对比两个配置文件
    import json
    
    print(f"\n📊 配置文件对比:")
    
    with open(original_bbox_file, 'r', encoding='utf-8') as f:
        config1 = json.load(f)
    
    with open(alternative_bbox_file, 'r', encoding='utf-8') as f:
        config2 = json.load(f)
    
    print(f"{'属性':<15} {'当前配置':<25} {'备选配置':<25}")
    print("-" * 70)
    print(f"{'bbox数量':<15} {len(config1):<25} {len(config2):<25}")
    
    # 分析第一个bbox的属性
    bbox1_name = list(config1.keys())[0]
    bbox2_name = list(config2.keys())[0]
    
    bbox1 = config1[bbox1_name]
    bbox2 = config2[bbox2_name]
    
    dims1 = bbox1['dimensions']
    dims2 = bbox2['dimensions']
    
    pos1 = bbox1['relative_matrix'][2][3]  # Z坐标
    pos2 = bbox2['relative_matrix'][2][3]  # Z坐标
    
    print(f"{'限位器尺寸':<15} {dims1[0]:.3f}m x {dims1[1]:.3f}m x {dims1[2]:.3f}m {dims2[0]:.3f}m x {dims2[1]:.3f}m x {dims2[2]:.3f}m")
    print(f"{'Z坐标(高度)':<15} {pos1:.3f}m{'':<15} {pos2:.3f}m")
    
    # 分析文件名线索
    print(f"\n🔍 文件名分析:")
    print(f"   当前: CAD_bounding_boxes.json")
    print(f"   备选: relative_bbox_poses_and_dims_删上面背面模型.json")
    print(f"   目标: 斜T梁CAD.ply")
    print(f"")
    print(f"💡 关键线索:")
    print(f"   - 备选配置明确标注'删上面背面模型'")
    print(f"   - 斜T梁CAD.ply 很可能就是删上面背面处理后的模型")
    print(f"   - 当前配置可能是完整模型的bbox定义")
    
    return True

def suggest_fix():
    """提供修复建议"""
    print(f"\n🔧 修复建议:")
    print("="*80)
    
    print("🎯 立即测试方案:")
    print("1. 修改 src/config.py 中的 BBOX_POSE_FILE:")
    print("   ```python")
    print("   BBOX_POSE_FILE = MODELS_DIR / 'relative_bbox_poses_and_dims_删上面背面模型.json'")
    print("   ```")
    print("")
    print("2. 重新运行斜T梁数据集配准测试")
    print("")
    print("3. 对比配准结果：")
    print("   - IoU 是否显著提升")
    print("   - 偏移问题是否解决")
    print("")
    
    print("🏗️ 长期解决方案:")
    print("- 为每个模型建立明确的配置文件对应关系")
    print("- 在配置文件中添加适用模型的注释说明")
    print("- 建立自动匹配机制避免配置错误")
    
    print("\n⚠️ 注意事项:")
    print("- 不要修改pipeline算法，保证其他数据集的兼容性")
    print("- 仅更改配置文件匹配关系")
    print("- 验证修复后不影响ruben回测_ALL数据集")

def create_config_fix():
    """创建配置修复版本"""
    print(f"\n📝 创建配置修复文件...")
    
    config_fix_content = '''# -*- coding: utf-8 -*-
"""
配置文件修复版本 - 使用正确的bbox配置文件匹配
"""

# 导入原始配置
from .config import *

# 【修复】使用正确的bbox配置文件
# 原问题：斜T梁CAD.ply 使用了错误的 CAD_bounding_boxes.json
# 修复：使用匹配的 relative_bbox_poses_and_dims_删上面背面模型.json

print("🔧 [CONFIG_FIX] 应用bbox配置文件修复")

# 覆盖bbox配置文件路径
BBOX_POSE_FILE = MODELS_DIR / 'relative_bbox_poses_and_dims_删上面背面模型.json'

print(f"   原配置: CAD_bounding_boxes.json")  
print(f"   新配置: {BBOX_POSE_FILE.name}")
print(f"   原因: 斜T梁CAD模型应该使用'删上面背面模型'的bbox配置")

# 验证文件存在性
if BBOX_POSE_FILE.exists():
    print(f"✅ [CONFIG_FIX] bbox配置文件存在: {BBOX_POSE_FILE}")
else:
    print(f"❌ [CONFIG_FIX] bbox配置文件不存在: {BBOX_POSE_FILE}")
    # 回退到原配置
    BBOX_POSE_FILE = MODELS_DIR / 'CAD_bounding_boxes.json'
    print(f"🔄 [CONFIG_FIX] 回退到原配置: {BBOX_POSE_FILE.name}")
'''
    
    config_fix_file = PROJECT_ROOT / 'src' / 'config_correct.py'
    with open(config_fix_file, 'w', encoding='utf-8') as f:
        f.write(config_fix_content)
    
    print(f"✅ 配置修复文件已创建: {config_fix_file}")
    
    return config_fix_file

def main():
    """主测试函数"""
    print("🎯 bbox配置文件匹配问题诊断")
    print("💡 假设：斜T梁配准失败是因为使用了错误的bbox配置文件")
    print("")
    
    success = True
    
    # 测试配置匹配
    if not test_bbox_config_match():
        success = False
    
    # 提供修复建议
    suggest_fix()
    
    # 创建修复配置
    try:
        config_fix_file = create_config_fix()
        print(f"\n🚀 下一步测试命令:")
        print(f"1. 使用修复配置运行: python -c \"import sys; sys.path.append('src'); import config_correct; print('配置已加载')\"")
        print(f"2. 或手动修改 src/config.py 中的 BBOX_POSE_FILE 路径")
    except Exception as e:
        print(f"❌ 创建配置修复文件失败: {e}")
        success = False
    
    print(f"\n{'='*80}")
    if success:
        print("🎉 诊断完成！强烈建议测试备选bbox配置文件")
        print("💯 这很可能就是问题的根本原因！")
    else:
        print("⚠️ 诊断过程中出现问题，请检查文件路径")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
