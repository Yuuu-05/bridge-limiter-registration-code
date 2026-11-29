# -*- coding: utf-8 -*-
import open3d as o3d
import numpy as np
from pathlib import Path

VISUALIZATION_ENABLED = False

# --- 项目根目录设置 ---
# 本文件（config.py）位于 'src' 目录中，此处自动推导项目根目录路径。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- 常用路径配置 ---
# 数据与模型所在的根目录。
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'

# 源数据文件夹（可在 main.py 中选择使用）。
# 目录名保持原样以匹配数据集。
SOURCE_DATA_FAIL = DATA_DIR / 'ruben回测_fail'
SOURCE_DATA = DATA_DIR / 'ruben回测'
SOURCE_DATA_ALL = DATA_DIR / 'ruben回测_ALL'

# 目标点云与 ROI 定义文件。
TARGET_MODEL_FILE = DATA_DIR / '成绵箱梁删上面背面.ply'
# TARGET_MODEL_FILE = DATA_DIR / 'ruben回测\垫高正前方2m\垫高正前方2m_002\PointCloud.ply'
# ROI 文件记录每个兴趣区域（ROI）的 3D 尺寸及位姿。
BBOX_POSE_FILE = MODELS_DIR / 'relative_bbox_poses_and_dims_删上面背面模型.json'

# YOLOv8 模型文件路径。
YOLO_MODEL_PATH = MODELS_DIR / 'best_2Drgb.pt'

# --- YOLO 检测相关配置 ---
# 置信度阈值；需与模型训练时保持一致。
YOLO_CONF_THRES = 0.25
# 检测类别；None 表示检测所有类别。
YOLO_CLASSES = None
# 检测结果缓存大小（LRU）。
DETECTOR_CACHE_SIZE = 64

# --- 3D 配准算法配置 ---
# 是否启用 RANSAC 初始对齐。False 时跳过 RANSAC，仅执行 ICP。
USE_RANSAC_REGISTRATION = False

# 是否使用加速版鲁棒配准算法（速度更快）。
USE_FAST_REGISTRATION = True

# 目标点云下采样体素尺寸，影响速度与精度。
# 值越小越精细，但耗时越高。
VOXEL_SIZE = 0.05

# 配准质量阈值。
# Fitness 值表示重合度，范围 [0, 1]，越接近 1 越好。
FITNESS_THRESHOLD = 0.6
# Inlier RMSE（内点均方误差）阈值，小于该值视为配准成功。
RMSE_THRESHOLD = VOXEL_SIZE * 1.5

# --- 2D/3D 验证与投影参数 ---
# 相机内参用于将 3D 点投影到 2D 图像。
# 取值需与采集设备的标定参数保持一致。
CAMERA_INTRINSICS = o3d.camera.PinholeCameraIntrinsic(
    width=1440,
    height=1080,
    fx=1574.8741455078,
    fy=1575.2298583984,
    cx=717.4777832031,
    cy=579.3901367188,
)

# 相机外参（单位矩阵表示未做外参标定）。
CAMERA_EXTRINSICS = np.eye(4)

# 是否使用 TEASER++ 做初始配准（噪声较大时再启用）。
USE_TEASER_REGISTRATION = False

# --- YOLO 验证相关 ---
# IoU 阈值；YOLO 投影结果高于该值视为通过验证。
IOU_THRESHOLD = 0.40
SAVE_VERIFICATION_VIS = True  # 是否保存 YOLO 验证可视化 PNG
SAVE_VERIFICATION_JSON = True  # 是否保存 YOLO 验证元信息 JSON

# --- ROI 生成配置 ---
# 是否启用视锥 ROI 生成逻辑。
USE_FRUSTUM_ROI = True

# ROI 生成方法，可选 'frustum' 或 'legacy'。
ROI_GENERATION_METHOD = 'frustum'

# 视锥深度范围（近、远平面，单位：米）。
FRUSTUM_DEPTH_RANGE = (0.5, 15.0)

# 是否启用自适应深度范围。
USE_ADAPTIVE_DEPTH = True

# ROI 候选过滤条件。
MIN_ROI_POINTS = 50  # ROI 内最少点数。
MAX_ROI_CANDIDATES = 5  # ROI 最大候选数量。

# 是否启用 ROI 可视化。
VISUALIZE_ROI_FRUSTUMS = False

# --- 线性配准（限位器）配置 ---
# 是否启用线性配准限位器辅助判断。
USE_LINEAR_REGISTRATION = False

# 线性拟合方法，可选 'ransac'、'weighted_least_squares'、'polynomial'。
LINEAR_FIT_METHOD = 'ransac'

# 线性配准置信度阈值，高于该值时判定传统 ICP 失败。
LINEAR_CONFIDENCE_THRESHOLD = 0.3

# 是否可视化线性配准结果。
VISUALIZE_LINEAR_REGISTRATION = False

# 限位器最少检测数量，小于该值无法执行线性配准。
MIN_LIMITER_DETECTIONS = 2

# 2D 结构投影到 3D 时的采样点数。
LINEAR_3D_SAMPLE_POINTS = 10

# 3D 投影回 2D 时的搜索半径（像素）。
LINEAR_PROJECTION_SEARCH_RADIUS = 20.0

# 是否启用精简日志输出（仅打印核心信息）。
SIMPLE_LOG_OUTPUT = True

# --- GPU 加速配置 ---
# 自动检测CUDA可用性
import torch
import os

_CUDA_AVAILABLE = torch.cuda.is_available()

# 检查是否强制使用CPU的环境变量或配置
_FORCE_CPU_ENV = os.getenv("FORCE_CPU", "false").lower() in ("true", "1", "yes")
_FORCE_CPU_CONFIG = True  # 手动设置为True可强制使用CPU

# 最终的GPU使用决策
_SHOULD_USE_GPU = (
    not _FORCE_CPU_ENV and 
    not _FORCE_CPU_CONFIG and 
    _CUDA_AVAILABLE
)

# 是否使用GPU加速（YOLO + Open3D CUDA）
USE_GPU = _SHOULD_USE_GPU

# GPU设备ID（-1表示CPU，0表示第一块GPU）
GPU_DEVICE_ID = 0 if USE_GPU else -1

# YOLO推理设备（'cuda:0' 或 'cpu'）
YOLO_DEVICE = 'cuda:0' if USE_GPU else 'cpu'

# 打印状态信息
if _FORCE_CPU_ENV:
    print("🔧 环境变量FORCE_CPU=true，强制使用CPU模式")
elif _FORCE_CPU_CONFIG:
    print("🔧 配置强制使用CPU模式")
elif not _CUDA_AVAILABLE:
    import warnings
    warnings.warn(
        "\n⚠️  CUDA不可用，将使用CPU模式运行。\n"
        "   如需GPU加速，请安装CUDA版本的PyTorch:\n"
        "   pip uninstall torch torchvision\n"
        "   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118\n"
        "   或访问: https://pytorch.org/get-started/locally/\n",
        UserWarning
    )
else:
    print(f"🚀 检测到CUDA可用，使用GPU模式: {YOLO_DEVICE}")

# Open3D CUDA加速（需要CUDA版本的Open3D）
# 注意：Open3D的GPU加速需要安装open3d-cpu或特定GPU版本
ENABLE_OPEN3D_CUDA = True  # 大部分Open3D操作仍在CPU，设为False避免错误

# --- 性能评估配置 ---
# 是否启用详细的分阶段计时
ENABLE_DETAILED_TIMING = True

# 是否在处理结束后打印性能统计报告
PRINT_PERFORMANCE_STATS = True
