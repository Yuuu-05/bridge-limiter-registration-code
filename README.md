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
│   ├── best_second.pt      # 当前默认权重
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
│   └── main.py             # 主程序入口
├── README.md               # 项目说明文件
└── requirements.txt        # Python依赖列表
```

## 获取代码、权重和数据
这两个私有仓库都需要读取权限。安装 Git LFS 后，在同一个父目录克隆它们。两个模型权重在代码仓库的 `models/` 下，实测点云、目标模型和图像在数据集仓库的 `data/` 下。

```bash
git lfs install
git clone https://github.com/Yuuu-05/bridge-limiter-registration-code.git
git clone https://github.com/Yuuu-05/bridge-limiter-registration-dataset.git
cd bridge-limiter-registration-code
git lfs pull
git -C ../bridge-limiter-registration-dataset lfs pull
```

从代码仓库根目录安装依赖并运行。项目默认使用 CPU。启用了交互可视化的配置需要图形桌面。PowerShell 示例：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:BRIDGE_DATA_DIR = (Resolve-Path "../bridge-limiter-registration-dataset/data").Path
python -m src.main
```

macOS 或 Linux 下使用 `source .venv/bin/activate` 激活环境，在运行前设置 `export BRIDGE_DATA_DIR="$PWD/../bridge-limiter-registration-dataset/data"`。数据已放在代码仓库自己的 `data/` 下时，可直接使用默认路径。

主程序读取 `ruben回测_ALL`，默认目标为 `斜T梁CAD.ply`，检测器使用 `models/best_second.pt`。通过 `python -m src.backtest_main` 对 `ruben回测` 运行交互式回测。`src/config.py` 和 `src/config_fix.py` 保存路径、阈值及局部原点补偿参数。

## 历史版本和输出
`archive/roi-cut/` 和 `archive/roi-fastV3/` 分别保存两个旧源码包的脚本、配置和说明，供对照历史算法。各版本共用的数据和模型保存在上述两个仓库中。当前入口位于顶层的 `src/`。`paper_figures/` 保存已有论文配图，私有数据集仓库的 `archive/` 保存历史验证结果及原始 CAD。
