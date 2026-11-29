import open3d as o3d
import numpy as np
from pathlib import Path

VISUALIZATION_ENABLED = True
# --- 项目根目录设置 ---True
# 该文件(config.py)假定位于'src'目录中，此代码会自动获取项目的根目录路径。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- 核心路径配置 ---
# 数据和模型的总目录
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'

# 源数据文件夹路径 (在 main.py 中选择使用哪个)
# ruben回测_fail为部分失败案例
SOURCE_DATA_FAIL = DATA_DIR / 'ruben回测_fail'
# “ruben回测为“垫高右前方2m”和“垫高右前方2m”
SOURCE_DATA = DATA_DIR / 'ruben回测_ALL'

# 目标模型文件和3D包围盒定义文件
# 作为配准基准的目标点云模型
TARGET_MODEL_FILE = DATA_DIR / '成绵箱梁删上面背面.ply'
#TARGET_MODEL_FILE = DATA_DIR / 'ruben回测\垫高正前方2m\垫高正前方2m_002\PointCloud.ply'
# 定义了模型上每个感兴趣区域(ROI)的3D包围盒尺寸和相对位姿
BBOX_POSE_FILE = MODELS_DIR / 'relative_bbox_poses_and_dims_删上面背面模型.json'

# YOLOv8 模型文件路径
YOLO_MODEL_PATH = MODELS_DIR / 'best_2Drgb.pt'


# --- 3D配准算法参数 ---
# 新增：RANSAC开关。如果为False，则跳过RANSAC，仅使用ICP进行局部配准。
USE_RANSAC_REGISTRATION = False

# 使用优化版本的配准算法（速度更快）
USE_FAST_REGISTRATION = True

# 体素大小，用于点云下采样。这是影响配准速度和精度的关键参数。
# 值越小，保留的细节越多，但计算量越大。
VOXEL_SIZE = 0.05

# 配准评估阈值
# Fitness值（重合度）的阈值，高于此值才认为初始配准可能成功。范围是[0, 1]，越接近1越好。
FITNESS_THRESHOLD = 0.6
# Inlier RMSE（内点均方根误差）的阈值，低于此值才认为初始配准可能成功。
RMSE_THRESHOLD = VOXEL_SIZE * 1.5


# --- 2D/3D验证与投影参数 ---
# 相机内参矩阵，用于将3D点投影到2D图像平面。
# 这些值需要与采集数据时使用的相机的标定参数严格一致。
CAMERA_INTRINSICS = o3d.camera.PinholeCameraIntrinsic(
    width=1440, height=1080,      # 图像宽度和高度（像素）
    fx=1574.8741455078, fy=1575.2298583984,  # x和y方向的焦距
    cx=717.4777832031, cy=579.3901367188    # 光心（主点）的x和y坐标
)

# 相机外参矩阵 - 实际上不需要，因为点云已经在相机坐标系中
# 点云是从相机深度图生成的，所以本身就是相机坐标系
# 这里设为单位矩阵（无变换）
CAMERA_EXTRINSICS = np.eye(4)  # 4x4单位矩阵：无坐标变换

# 是否使用TEASER++进行初始配准 (推荐开启以提高鲁棒性)
USE_TEASER_REGISTRATION = False

# --- YOLO验证参数 ---
# IoU (Intersection over Union) 阈值。
# 2D验证时，理论框与YOLO检测框的交并比高于此值，才认为验证通过。
IOU_THRESHOLD = 0.35

# --- C1 创新点：跨模态候选生成（2D→3D）参数 ---
# 是否启用视锥ROI生成方法
USE_FRUSTUM_ROI = True

# ROI生成方法：'frustum'（视锥方法）或 'legacy'（原始方法）
ROI_GENERATION_METHOD = 'frustum'

# 视锥深度范围参数
FRUSTUM_DEPTH_RANGE = (0.5, 15.0)  # (近平面, 远平面) 单位：米

# 是否使用自适应深度范围
USE_ADAPTIVE_DEPTH = True

# ROI候选过滤参数
MIN_ROI_POINTS = 50  # ROI中最少点数
MAX_ROI_CANDIDATES = 5  # 最大ROI候选数量

# 是否启用ROI可视化
VISUALIZE_ROI_FRUSTUMS = False

# --- 线性连接配准参数 ---
# 是否启用线性连接配准（基于限位器检测框的线性连接）
USE_LINEAR_REGISTRATION = False

# 线性拟合方法：'ransac', 'weighted_least_squares', 'polynomial'
LINEAR_FIT_METHOD = 'ransac'

# 线性配准置信度阈值（低于此值会回退到传统RANSAC+ICP方法）
LINEAR_CONFIDENCE_THRESHOLD = 0.3

# 是否可视化线性配准过程
VISUALIZE_LINEAR_REGISTRATION = False

# 限位器检测的最小数量（少于此数量无法进行线性配准）
MIN_LIMITER_DETECTIONS = 2

# 2D线性结构投影到3D时的采样点数量
LINEAR_3D_SAMPLE_POINTS = 10

# 3D点投影到2D时的搜索半径（像素）
LINEAR_PROJECTION_SEARCH_RADIUS = 20.0
