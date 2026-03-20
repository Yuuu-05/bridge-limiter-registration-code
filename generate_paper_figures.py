# -*- coding: utf-8 -*-
"""
生成论文系统流程图的脚本
生成以下四张图片：
1. YOLO识别2D图像（含bounding box）
2. Frustum ROI切割后的视锥点云
3. CAD模型语义切割后的目标点云  
4. 最终鲁棒配准后的点云对比图
"""

import os
import sys
import numpy as np
import open3d as o3d
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import json
import copy
from typing import List, Tuple, Optional

# 添加src路径以导入项目模块
sys.path.append(str(Path(__file__).parent / 'src'))

from src import config
from src.utils.detector import get_global_detector
from src.utils.frustum_roi_utils import FrustumROIGenerator, enhanced_crop_pcd_by_yolo_boxes
from src.utils.geometry_utils import get_target_pcd_in_roi
from src.utils.file_utils import find_png_in_same_dir
from src.core.robust_registration_optimized import robust_registration_with_yolo_guidance_fast
from src.pipeline.session import build_target_index

class PaperFigureGenerator:
    """论文图片生成器"""
    
    def __init__(self, output_dir: str = "paper_figures"):
        """初始化"""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        print(f"图片输出目录: {self.output_dir.absolute()}")
        
        # 初始化检测器
        self.detector = get_global_detector()
        
        # 加载目标点云
        self.target_pcd_full = o3d.io.read_point_cloud(str(config.TARGET_MODEL_FILE))
        self.target_pcd_cropped = get_target_pcd_in_roi(
            self.target_pcd_full, str(config.BBOX_POSE_FILE)
        )
        
        # 创建目标索引
        self.target_index = build_target_index(self.target_pcd_cropped, config.VOXEL_SIZE)
        
        print(f"✅ 初始化完成")
        print(f"   - 目标点云: {len(self.target_pcd_full.points)} -> {len(self.target_pcd_cropped.points)} 点")
        
    def generate_yolo_detection_figure(self, sample_data_path: str) -> Optional[str]:
        """
        生成YOLO检测2D图像（含bbox）
        
        Args:
            sample_data_path: 样本数据路径（包含.ply和对应的.png文件）
            
        Returns:
            保存的图片路径
        """
        print("\n=== 生成YOLO检测图像 ===")
        
        # 查找PNG文件
        png_path = find_png_in_same_dir(sample_data_path)
        if not png_path or not Path(png_path).exists():
            print(f"❌ 未找到对应的PNG图像: {sample_data_path}")
            return None
            
        print(f"处理图像: {png_path}")
        
        # YOLO检测
        detection = self.detector.detect(
            png_path,
            conf=config.YOLO_CONF_THRES,
            classes=config.YOLO_CLASSES
        )
        
        boxes = detection.get("boxes", [])
        scores = detection.get("scores", [])
        image = detection.get("image")
        
        if not boxes:
            print("❌ YOLO未检测到任何目标")
            return None
            
        print(f"✅ 检测到 {len(boxes)} 个目标")
        
        # 创建可视化图像
        fig, ax = plt.subplots(1, 1, figsize=(12, 9))
        
        # 显示原始图像 (BGR -> RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image_rgb)
        
        # 绘制检测框
        colors = ['red', 'blue', 'green', 'yellow', 'purple']
        for i, ((x1, y1, x2, y2), score) in enumerate(zip(boxes, scores)):
            color = colors[i % len(colors)]
            
            # 绘制边界框
            rect = patches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=3, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            
            # 添加标签
            ax.text(x1, y1-10, f'Object {i+1}: {score:.3f}', 
                   bbox=dict(facecolor=color, alpha=0.7), 
                   fontsize=12, color='white', weight='bold')
        
        ax.axis('off')
        
        # 保存图片
        output_path = self.output_dir / "1_yolo_detection_with_bbox.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ YOLO检测图像已保存: {output_path}")
        return str(output_path)
    
    def generate_frustum_roi_figure(self, sample_data_path: str) -> Optional[str]:
        """
        生成Frustum ROI切割后的视锥点云图像
        
        Args:
            sample_data_path: 样本数据路径
            
        Returns:
            保存的图片路径
        """
        print("\n=== 生成Frustum ROI视锥点云图像 ===")
        
        # 加载源点云
        source_pcd = o3d.io.read_point_cloud(sample_data_path)
        if not source_pcd.has_points():
            print(f"❌ 源点云为空: {sample_data_path}")
            return None
            
        # 查找PNG并进行YOLO检测
        png_path = find_png_in_same_dir(sample_data_path)
        if not png_path:
            print(f"❌ 未找到PNG图像")
            return None
            
        detection = self.detector.detect(png_path, conf=config.YOLO_CONF_THRES)
        boxes = detection.get("boxes", [])
        
        if not boxes:
            print(f"❌ YOLO未检测到目标")
            return None
            
        boxes_np = np.array(boxes, dtype=int).reshape(-1, 4)
        print(f"处理源点云: {len(source_pcd.points)} 点")
        print(f"YOLO检测框: {len(boxes_np)} 个")
        
        # 执行Frustum ROI切割
        source_pcd_cropped = enhanced_crop_pcd_by_yolo_boxes(
            source_pcd,
            boxes_np,
            config.CAMERA_INTRINSICS,
            config.CAMERA_EXTRINSICS,
            method='frustum'
        )
        
        if not source_pcd_cropped.has_points():
            print("❌ ROI切割后点云为空")
            return None
            
        print(f"✅ ROI切割完成: {len(source_pcd_cropped.points)} 点")
        
        # 可视化ROI点云（使用正对视角）
        self._save_pointcloud_visualization(
            source_pcd_cropped,
            title="Frustum ROI Extracted Point Cloud",
            output_path=self.output_dir / "2_frustum_roi_pointcloud.png",
            color=[1.0, 0.831, 0.333],  # 黄色 #FFD455
            front_view=True  # 使用正对视角
        )
        
        # 同时生成原始点云对比图
        self._save_pointcloud_comparison(
            source_pcd, source_pcd_cropped,
            "Original Point Cloud", "Frustum ROI Extracted",
            self.output_dir / "2_frustum_roi_comparison.png"
        )
        
        return str(self.output_dir / "2_frustum_roi_pointcloud.png")
    
    def generate_target_semantic_figure(self) -> str:
        """
        生成CAD模型语义切割后的目标点云图像
        
        Returns:
            保存的图片路径
        """
        print("\n=== 生成目标点云语义切割图像 ===")
        
        print(f"目标点云: {len(self.target_pcd_cropped.points)} 点")
        
        # 可视化语义切割后的目标点云
        self._save_pointcloud_visualization(
            self.target_pcd_cropped,
            title="Semantically Segmented CAD Model",
            output_path=self.output_dir / "3_target_semantic_segmentation.png",
            color=[0.278, 0.796, 1.0]  # 蓝色 #47CBFF
        )
        
        # 单独保存CAD模型图片
        self._save_pointcloud_visualization(
            self.target_pcd_cropped,
            title="CAD Model Only",
            output_path=self.output_dir / "3_cad_model_only.png",
            color=[0.278, 0.796, 1.0]  # 蓝色 #47CBFF
        )
        
        # 同时生成完整CAD模型对比图
        self._save_pointcloud_comparison(
            self.target_pcd_full, self.target_pcd_cropped,
            "Complete CAD Model", "Semantic ROI Segmentation",
            self.output_dir / "3_target_segmentation_comparison.png"
        )
        
        return str(self.output_dir / "3_target_semantic_segmentation.png")
    
    def generate_registration_result_figure(self, sample_data_path: str) -> Optional[str]:
        """
        生成最终鲁棒配准后的点云图像
        
        Args:
            sample_data_path: 样本数据路径
            
        Returns:
            保存的图片路径
        """
        print("\n=== 生成鲁棒配准结果图像 ===")
        
        # 加载并切割源点云
        source_pcd = o3d.io.read_point_cloud(sample_data_path)
        png_path = find_png_in_same_dir(sample_data_path)
        
        if not png_path:
            print(f"❌ 未找到PNG图像")
            return None
            
        detection = self.detector.detect(png_path, conf=config.YOLO_CONF_THRES)
        boxes = detection.get("boxes", [])
        
        if not boxes:
            print(f"❌ YOLO未检测到目标")
            return None
            
        boxes_np = np.array(boxes, dtype=int).reshape(-1, 4)
        
        # ROI切割
        source_pcd_cropped = enhanced_crop_pcd_by_yolo_boxes(
            source_pcd, boxes_np, config.CAMERA_INTRINSICS, 
            config.CAMERA_EXTRINSICS, method='frustum'
        )
        
        if not source_pcd_cropped.has_points():
            print("❌ 源点云ROI切割失败")
            return None
            
        print(f"源点云ROI: {len(source_pcd_cropped.points)} 点")
        
        # 执行鲁棒配准
        try:
            transform_matrix, reg_time = robust_registration_with_yolo_guidance_fast(
                source_pcd_cropped,
                self.target_pcd_cropped,
                boxes_np,
                config.CAMERA_INTRINSICS,
                config.VOXEL_SIZE,
                target_index=self.target_index
            )
            print(f"✅ 配准完成，耗时: {reg_time:.2f}s")
        except Exception as e:
            print(f"❌ 配准失败: {e}")
            return None
        
        # 应用变换
        source_aligned = copy.deepcopy(source_pcd_cropped).transform(transform_matrix)
        
        # 评估配准质量
        evaluation = o3d.pipelines.registration.evaluate_registration(
            source_aligned, self.target_pcd_cropped, config.VOXEL_SIZE * 1.5
        )
        
        print(f"配准质量 - Fitness: {evaluation.fitness:.4f}, RMSE: {evaluation.inlier_rmse:.4f}")
        
        # 生成配准前后对比图
        self._save_registration_comparison(
            source_pcd_cropped, source_aligned, self.target_pcd_cropped,
            self.output_dir / "4_registration_result.png"
        )
        
        return str(self.output_dir / "4_registration_result.png")
    
    def _save_pointcloud_visualization(self, pcd: o3d.geometry.PointCloud, 
                                     title: str, output_path: Path,
                                     color: Optional[List[float]] = None,
                                     front_view: bool = False):
        """保存点云可视化图像"""
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1200, height=900)
        
        # 设置点云颜色
        if color:
            pcd_colored = copy.deepcopy(pcd)
            pcd_colored.paint_uniform_color(color)
        else:
            pcd_colored = pcd
            
        vis.add_geometry(pcd_colored)
        
        # 设置视角
        ctr = vis.get_view_control()
        if front_view:
            # Frustum专用视角 - 从正对视角逆时针旋转90°并稍微偏移
            ctr.set_front([-0.9, 0.2, -0.1])  # 从左侧稍微偏移观看
            ctr.set_lookat(pcd.get_center())
            ctr.set_up([0, 1, 0])  # Y轴向上
            ctr.set_zoom(0.9)
        else:
            # 默认视角 - 倾斜视角
            ctr.set_front([0.5, 0.5, -0.7])
            ctr.set_lookat(pcd.get_center())
            ctr.set_up([0, 0, 1])
            ctr.set_zoom(0.8)
        
        # 渲染并保存
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_path))
        vis.destroy_window()
        
        print(f"✅ 点云可视化已保存: {output_path}")
    
    def _save_pointcloud_comparison(self, pcd1: o3d.geometry.PointCloud, pcd2: o3d.geometry.PointCloud,
                                   title1: str, title2: str, output_path: Path):
        """保存点云对比图像"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 临时保存两个点云的截图
        temp_path1 = self.output_dir / "temp1.png"
        temp_path2 = self.output_dir / "temp2.png"
        
        # 根据不同的对比场景使用合适的颜色
        if "Frustum" in title2:
            color1, color2 = [0.5, 0.5, 0.5], [1.0, 0.831, 0.333]  # 灰色 vs 黄色
        elif "Semantic" in title2:
            color1, color2 = [0.278, 0.796, 1.0], [0.278, 0.796, 1.0]  # 蓝色 vs 蓝色
        else:
            color1, color2 = [0.3, 0.3, 0.8], [0.8, 0.3, 0.3]  # 默认配色
            
        self._save_pointcloud_visualization(pcd1, title1, temp_path1, color1)
        self._save_pointcloud_visualization(pcd2, title2, temp_path2, color2)
        
        # 读取并显示
        if temp_path1.exists():
            img1 = cv2.imread(str(temp_path1))
            img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
            ax1.imshow(img1)
            ax1.set_title(title1, fontsize=14, weight='bold')
            ax1.axis('off')
            temp_path1.unlink()  # 删除临时文件
        
        if temp_path2.exists():
            img2 = cv2.imread(str(temp_path2))
            img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
            ax2.imshow(img2)
            ax2.set_title(title2, fontsize=14, weight='bold')
            ax2.axis('off')
            temp_path2.unlink()  # 删除临时文件
            
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 对比图像已保存: {output_path}")
    
    def _save_registration_comparison(self, source_original: o3d.geometry.PointCloud,
                                    source_aligned: o3d.geometry.PointCloud,
                                    target: o3d.geometry.PointCloud,
                                    output_path: Path):
        """保存配准前后对比图像"""
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1600, height=600)
        
        # 配准前：源点云(蓝色) + 目标点云(红色)，分离显示
        source_before = copy.deepcopy(source_original)
        source_before.paint_uniform_color([0.2, 0.2, 0.8])  # 蓝色
        # 将配准前的源点云稍微偏移以便观察
        source_before.translate([2, 0, 0])
        
        # 配准后：对齐的源点云(黄色) + 目标点云(蓝色)
        source_after = copy.deepcopy(source_aligned)
        source_after.paint_uniform_color([1.0, 0.831, 0.333])  # 黄色 #FFD455
        
        target_vis = copy.deepcopy(target)
        target_vis.paint_uniform_color([0.278, 0.796, 1.0])  # 蓝色 #47CBFF
        
        # 添加所有点云
        vis.add_geometry(source_before)
        vis.add_geometry(source_after)  
        vis.add_geometry(target_vis)
        
        # 设置视角
        ctr = vis.get_view_control()
        ctr.set_front([0.5, 0.5, -0.7])
        ctr.set_lookat([1, 0, 0])  # 观察中心点
        ctr.set_up([0, 0, 1])
        ctr.set_zoom(0.6)
        
        # 渲染并保存
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_path))
        vis.destroy_window()
        
        print(f"✅ 配准对比图像已保存: {output_path}")
    
    def generate_all_figures(self, sample_data_path: str):
        """生成所有论文图片"""
        print(f"\n🚀 开始生成论文流程图，样本数据: {sample_data_path}")
        
        results = {}
        
        # 1. YOLO检测图像
        results['yolo'] = self.generate_yolo_detection_figure(sample_data_path)
        
        # 2. Frustum ROI点云
        results['roi'] = self.generate_frustum_roi_figure(sample_data_path)
        
        # 3. 目标语义切割点云  
        results['target'] = self.generate_target_semantic_figure()
        
        # 4. 配准结果
        results['registration'] = self.generate_registration_result_figure(sample_data_path)
        
        # 生成汇总信息
        self._generate_summary_report(results)
        
        return results
    
    def _generate_summary_report(self, results):
        """生成汇总报告"""
        summary_path = self.output_dir / "generation_summary.txt"
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("论文系统流程图生成报告\n")
            f.write("=" * 40 + "\n\n")
            
            f.write("生成的图片文件:\n")
            for key, path in results.items():
                if path:
                    f.write(f"  ✅ {key}: {path}\n")
                else:
                    f.write(f"  ❌ {key}: 生成失败\n")
            
            f.write("\n图片说明:\n")
            f.write("  1. YOLO检测图像: 显示2D图像中YOLO检测到的目标边界框\n")
            f.write("  2. Frustum ROI点云: 基于2D检测框反投影生成的3D视锥ROI切割结果\n")  
            f.write("  3. 目标语义切割: CAD模型根据ROI配置进行语义切割的结果\n")
            f.write("  4. 配准结果: 最终鲁棒配准算法的点云对齐结果\n")
        
        print(f"\n📋 生成报告已保存: {summary_path}")


def find_sample_data() -> Optional[str]:
    """查找合适的样本数据"""
    from src.utils.file_utils import find_ply_files
    
    # 尝试不同的数据源
    data_sources = [config.SOURCE_DATA_ALL, config.SOURCE_DATA, config.SOURCE_DATA_FAIL]
    
    for source in data_sources:
        if source.exists():
            ply_files = find_ply_files(source)
            if ply_files:
                # 选择第一个有对应PNG的文件
                for ply_file in ply_files[:5]:  # 只检查前5个
                    png_path = find_png_in_same_dir(ply_file)
                    if png_path and Path(png_path).exists():
                        return str(ply_file)
    
    return None


def main():
    """主函数"""
    print("🎨 论文系统流程图生成器")
    print("=" * 50)
    
    # 使用指定的数据路径
    specified_path = r"D:\终极版点云\点云配准验证_roi切割fastV2\data\ruben回测_ALL\2D对齐关\垫高正前方1.5m\004"
    
    # 在指定目录下查找ply文件
    specified_dir = Path(specified_path)
    if not specified_dir.exists():
        print(f"❌ 指定的数据目录不存在: {specified_path}")
        return
    
    # 查找ply文件，通常是PointCloud.ply
    sample_data = None
    ply_candidates = ["PointCloud.ply", "pointcloud.ply", "point_cloud.ply"]
    
    for candidate in ply_candidates:
        ply_path = specified_dir / candidate
        if ply_path.exists():
            sample_data = str(ply_path)
            break
    
    # 如果没找到常见名称，搜索所有.ply文件
    if not sample_data:
        ply_files = list(specified_dir.glob("*.ply"))
        if ply_files:
            sample_data = str(ply_files[0])
    
    if not sample_data:
        print(f"❌ 在指定目录下未找到.ply文件: {specified_path}")
        return
        
    print(f"📁 使用指定样本数据: {sample_data}")
    
    # 创建生成器
    try:
        generator = PaperFigureGenerator()
        
        # 生成所有图片
        results = generator.generate_all_figures(sample_data)
        
        # 输出结果
        print("\n" + "=" * 50)
        print("🎉 图片生成完成！")
        success_count = sum(1 for path in results.values() if path is not None)
        print(f"成功生成 {success_count}/4 张图片")
        
        if success_count > 0:
            print(f"\n📂 所有图片保存在: {generator.output_dir.absolute()}")
            print("\n生成的图片:")
            for key, path in results.items():
                if path:
                    print(f"  ✅ {Path(path).name}")
                else:
                    print(f"  ❌ {key}: 生成失败")
        else:
            print("❌ 未成功生成任何图片，请检查数据和配置")
            
    except Exception as e:
        print(f"❌ 生成过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
