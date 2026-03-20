# 3D点云配准与多模态验证流程

本项目实现了一个完整且自动化的流程，用于将源点云（例如来自扫描仪的实时数据）与一个标准的目标3D模型进行精确配准，并通过创新的多模态交叉验证方法，确保配准结果的准确性和可靠性。

该流程结合了经典的3D配准算法（FPFH, RANSAC, ICP）和现代的2D深度学习目标检测技术（YOLOv8），形成了一个从粗到精、再到验证的闭环系统。

## 功能特性

- **自动化配准**: 实现了从数据加载到最终对齐的全自动处理流程。
- **经典3D配准**:
  - 使用 **FPFH (Fast Point Feature Histograms)** 进行高效的特征描述。
  - 采用 **RANSAC** 进行稳健的全局粗配准，以获得良好的初始变换矩阵。
  - 应用 **Point-to-Plane ICP (Iterative Closest Point)** 进行精细配准，以达到高精度对齐。
- **多模态交叉验证**:
  - 将3D目标模型的感兴趣区域（ROI）投影到2D图像平面，生成“理论预测框”。
  - 使用在真实图像上训练的 **YOLOv8 模型** 对源数据对应的2D图像进行目标检测，生成“实际检测框”。
  - 通过计算理论框与实际框之间的 **平均交并比（IoU）**，对3D配准的位姿进行二次验证，极大提升了结果的可靠性。

## 项目结构

```
.
├── data/                   # 存放部分.ply点云数据和对应深度图
│   ├── ruben回测/           # 垫高右前方2m和垫高正前方2m数据
│   ├── ruben回测_fail/      # 部分失败数据
│   └── 成绵箱梁删上面背面.ply (目标模型)
├── models/                 # 存放YOLO钢筋模型和3D包围盒位姿文件
│   ├── best_2Drgb.pt
│   └── relative_bbox_poses_and_dims_删上面背面模型.json
├── src/                    # 核心源代码目录
│   ├── core/
│   │   ├── registration.py # 3D配准
│   │   └── verification.py # 2D/3D交叉验证
│   ├── utils/
│   │   ├── file_utils.py      #文件操作工具
│   │   ├── geometry_utils.py  #灰度图与理论框生成
│   │   └── visualization_utils.py  #可视化生成
│   ├── config.py           # 全局配置文件
│   ├── main.py             # 主程序入口
│   └── run_3d_2d_verification.py (原始脚本，可单独运行)
├── README.md               # 项目说明文件
└── requirements.txt        # Python依赖列表
```

## 安装指南

1.  **克隆或下载项目**

2.  **创建并激活Python虚拟环境** (推荐)
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **安装依赖项**
    进入项目根目录，运行以下命令来安装所有必需的库：
    ```bash
    cd 点云配准验证
    pip install -r requirements.txt
    ```

## 使用方法

通过 `main.py` 脚本启动程序。程序支持通过命令行参数指定要处理的源点云数据所在的目录。

- **基本用法**:
  ```bash
  cd src
  # 在 src 目录下运行
  python -m src.main
  ```

- **配置文件说明**:
  - 项目的所有关键参数都集中在 `src/config.py` 文件中，方便统一管理。
  - **路径配置**: `TARGET_MODEL_FILE`, `BBOX_POSE_FILE`, `YOLO_MODEL_PATH` 等。
  - **算法参数**: `VOXEL_SIZE`, `FITNESS_THRESHOLD`, `IOU_THRESHOLD` 等。
  - 在运行前，请确保 `config.py` 中的路径指向正确的文件。

程序将会循环处理指定输入目录下的每一个 `.ply` 文件，并为每一个文件执行完整的配准和验证流程。在处理结束时，会打印一份包含所有文件处理结果的总结报告。

如需修改输入的点云文件路径，先将点云文件放到data文件夹中，再在config.py文件中添加路径
    ```bash
SOURCE_DATA_XXX = DATA_DIR / '文件名'
    ```，最后在main.py中选择路径    ```bash
    root_folder = config.SOURCE_DATA_XXX
    ```
