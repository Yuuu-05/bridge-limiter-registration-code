# -*- coding: utf-8 -*-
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
