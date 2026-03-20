# -*- coding: utf-8 -*-
"""
配置文件修复版本 - 添加限位器局部原点偏移补偿
"""

# 导入原始配置
from .config import *

# 【新增】限位器CAD模型局部原点偏移补偿
# 这个偏移量用于解决 relative_matrix 语义定义不一致的问题
# 
# 问题描述：
# - 代码假设：relative_matrix 的平移向量表示限位器几何中心位置
# - 实际情况：relative_matrix 的平移向量可能表示限位器特征点位置（如安装孔、模型原点等）
#
# 解决方案：
# LOCAL_ORIGIN_OFFSET = 限位器特征点相对于几何中心的偏移量
# 
# 坐标系定义：
# - X: 右方向为正
# - Y: 前方向为正  
# - Z: 上方向为正

# 【重要】这些值需要通过可视化工具测量确定！
# 基于常见限位器CAD模型的经验值：

# 方案1：Z轴偏移（常见：模型原点在底面，几何中心在中间）
# LOCAL_ORIGIN_OFFSET = np.array([0.0, 0.0, 0.114])  # Z偏移 = dimensions[2]/2 = 0.228/2 = 0.114

# 方案2：复合偏移（如果是复杂的特征点定义）
# LOCAL_ORIGIN_OFFSET = np.array([0.05, 0.05, 0.114])  # X、Y、Z综合偏移

# 方案3：基于精确数据分析的偏移补偿
# 通过 analyze_bbox_precision.py 分析得出的精确值
LOCAL_ORIGIN_OFFSET = np.array([0.0000000000, 0.0048445612, 0.1140996218])  # 精确XYZ偏移

# 【调试选项】是否启用偏移补偿
ENABLE_LOCAL_ORIGIN_COMPENSATION = True

# 【调试选项】是否打印偏移补偿信息
DEBUG_ORIGIN_OFFSET = True

print(f"🔧 加载配置修复版本")
if ENABLE_LOCAL_ORIGIN_COMPENSATION:
    print(f"✅ 启用局部原点偏移补偿: {LOCAL_ORIGIN_OFFSET}")
else:
    print(f"⚠️ 局部原点偏移补偿已禁用")
