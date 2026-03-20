"""
IoU可视化分析和增强工具
分析现有IoU结果并生成更丰富的可视化报告
"""
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import glob
import seaborn as sns
from typing import List, Dict, Tuple
import pandas as pd

class IoUVisualizationAnalyzer:
    """IoU可视化分析器"""
    
    def __init__(self, outputs_dir: str = "outputs"):
        self.outputs_dir = Path(outputs_dir)
        self.results = []
        self.load_results()
    
    def load_results(self):
        """加载所有IoU验证结果"""
        json_files = list(self.outputs_dir.glob("verification_*_IoU*.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 提取文件名中的IoU值作为验证
                filename = json_file.stem
                iou_str = filename.split('IoU')[-1]
                file_iou = float(iou_str)
                
                data['file_path'] = str(json_file)
                data['image_path'] = str(json_file.with_suffix('.png'))
                data['file_iou'] = file_iou
                self.results.append(data)
            except Exception as e:
                print(f"加载 {json_file} 时出错: {e}")
        
        print(f"成功加载 {len(self.results)} 个IoU验证结果")
    
    def generate_iou_distribution_plot(self, save_path: str = "iou_distribution.png"):
        """生成IoU分布图"""
        if not self.results:
            print("没有可用的结果数据")
            return
        
        ious = [r['iou'] for r in self.results]
        
        plt.figure(figsize=(12, 8))
        
        # 子图1: 直方图
        plt.subplot(2, 2, 1)
        plt.hist(ious, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('IoU分布直方图')
        plt.xlabel('IoU值')
        plt.ylabel('频次')
        plt.grid(True, alpha=0.3)
        
        # 子图2: 箱线图
        plt.subplot(2, 2, 2)
        plt.boxplot(ious, vert=True)
        plt.title('IoU分布箱线图')
        plt.ylabel('IoU值')
        plt.grid(True, alpha=0.3)
        
        # 子图3: 累积分布
        plt.subplot(2, 2, 3)
        sorted_ious = sorted(ious)
        cumulative = np.arange(1, len(sorted_ious) + 1) / len(sorted_ious)
        plt.plot(sorted_ious, cumulative, marker='o', linestyle='-')
        plt.title('IoU累积分布函数')
        plt.xlabel('IoU值')
        plt.ylabel('累积概率')
        plt.grid(True, alpha=0.3)
        
        # 子图4: 统计信息
        plt.subplot(2, 2, 4)
        plt.axis('off')
        stats_text = f"""
        统计信息:
        
        样本数量: {len(ious)}
        平均IoU: {np.mean(ious):.4f}
        中位数IoU: {np.median(ious):.4f}
        标准差: {np.std(ious):.4f}
        最小值: {min(ious):.4f}
        最大值: {max(ious):.4f}
        
        阈值分析 (0.4):
        通过率: {sum(1 for iou in ious if iou >= 0.4) / len(ious) * 100:.1f}%
        通过样本: {sum(1 for iou in ious if iou >= 0.4)}/{len(ious)}
        """
        plt.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"IoU分布图已保存到: {save_path}")
    
    def generate_detailed_comparison(self, num_samples: int = 6, save_path: str = "detailed_comparison.png"):
        """生成详细的对比可视化"""
        if len(self.results) < num_samples:
            num_samples = len(self.results)
        
        # 选择不同IoU范围的样本
        sorted_results = sorted(self.results, key=lambda x: x['iou'])
        indices = np.linspace(0, len(sorted_results) - 1, num_samples, dtype=int)
        selected_results = [sorted_results[i] for i in indices]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, result in enumerate(selected_results):
            if i >= len(axes):
                break
            
            try:
                img = cv2.imread(result['image_path'])
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                axes[i].imshow(img)
                axes[i].set_title(f"IoU: {result['iou']:.4f}\n状态: {'PASSED' if result['iou'] >= result.get('iou_threshold', 0.4) else 'FAILED'}", 
                                fontsize=12)
                axes[i].axis('off')
            except Exception as e:
                axes[i].text(0.5, 0.5, f'图片加载失败\n{e}', ha='center', va='center')
                axes[i].set_title(f"IoU: {result['iou']:.4f}")
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"详细对比图已保存到: {save_path}")
    
    def generate_performance_analysis(self, save_path: str = "performance_analysis.png"):
        """生成性能分析图表"""
        if not self.results:
            return
        
        # 分析不同IoU范围的分布
        iou_ranges = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
        range_counts = []
        range_labels = []
        
        for start, end in iou_ranges:
            count = sum(1 for r in self.results if start <= r['iou'] < end)
            range_counts.append(count)
            range_labels.append(f'{start}-{end}')
        
        # 最后一个范围包含1.0
        range_counts[-1] += sum(1 for r in self.results if r['iou'] == 1.0)
        
        plt.figure(figsize=(15, 10))
        
        # 子图1: IoU范围分布饼图
        plt.subplot(2, 3, 1)
        plt.pie(range_counts, labels=range_labels, autopct='%1.1f%%', startangle=90)
        plt.title('IoU范围分布')
        
        # 子图2: 成功率分析
        plt.subplot(2, 3, 2)
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        success_rates = []
        for thresh in thresholds:
            success_rate = sum(1 for r in self.results if r['iou'] >= thresh) / len(self.results) * 100
            success_rates.append(success_rate)
        
        plt.plot(thresholds, success_rates, marker='o', linewidth=2, markersize=6)
        plt.title('不同阈值下的成功率')
        plt.xlabel('IoU阈值')
        plt.ylabel('成功率 (%)')
        plt.grid(True, alpha=0.3)
        
        # 子图3: IoU随时间变化（如果有时间信息的话，这里用索引代替）
        plt.subplot(2, 3, 3)
        ious = [r['iou'] for r in self.results]
        plt.plot(range(len(ious)), ious, alpha=0.7, linewidth=1)
        plt.title('IoU随样本变化趋势')
        plt.xlabel('样本索引')
        plt.ylabel('IoU值')
        plt.grid(True, alpha=0.3)
        
        # 子图4: 图像尺寸分析
        plt.subplot(2, 3, 4)
        if all('work_size' in r for r in self.results):
            widths = [r['work_size'][0] for r in self.results]
            heights = [r['work_size'][1] for r in self.results]
            plt.scatter(widths, heights, c=[r['iou'] for r in self.results], 
                       cmap='viridis', alpha=0.7)
            plt.colorbar(label='IoU值')
            plt.title('图像尺寸与IoU关系')
            plt.xlabel('宽度')
            plt.ylabel('高度')
        else:
            plt.text(0.5, 0.5, '无图像尺寸数据', ha='center', va='center')
            plt.title('图像尺寸分析')
        
        # 子图5: 检测框数量分析
        plt.subplot(2, 3, 5)
        if all('cache_boxes' in r for r in self.results):
            box_counts = [r['cache_boxes'] for r in self.results]
            unique_counts = sorted(list(set(box_counts)))
            count_freq = [box_counts.count(c) for c in unique_counts]
            
            plt.bar(unique_counts, count_freq, alpha=0.7)
            plt.title('检测框数量分布')
            plt.xlabel('检测框数量')
            plt.ylabel('频次')
        else:
            plt.text(0.5, 0.5, '无检测框数据', ha='center', va='center')
            plt.title('检测框数量分析')
        
        # 子图6: 综合评分
        plt.subplot(2, 3, 6)
        excellent = sum(1 for r in self.results if r['iou'] >= 0.7)
        good = sum(1 for r in self.results if 0.5 <= r['iou'] < 0.7)
        fair = sum(1 for r in self.results if 0.3 <= r['iou'] < 0.5)
        poor = sum(1 for r in self.results if r['iou'] < 0.3)
        
        categories = ['优秀\n(≥0.7)', '良好\n(0.5-0.7)', '一般\n(0.3-0.5)', '差\n(<0.3)']
        counts = [excellent, good, fair, poor]
        colors = ['green', 'lightgreen', 'orange', 'red']
        
        bars = plt.bar(categories, counts, color=colors, alpha=0.7)
        plt.title('配准质量评级')
        plt.ylabel('样本数量')
        
        # 添加数值标签
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"性能分析图已保存到: {save_path}")
    
    def export_detailed_report(self, save_path: str = "iou_detailed_report.html"):
        """导出详细的HTML报告"""
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>IoU验证结果详细报告</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                .header { background-color: #f0f0f0; padding: 20px; border-radius: 5px; }
                .stats { background-color: #e8f4fd; padding: 15px; margin: 10px 0; border-radius: 5px; }
                .result-item { border: 1px solid #ccc; margin: 10px 0; padding: 15px; border-radius: 5px; }
                .success { background-color: #d4edda; }
                .failure { background-color: #f8d7da; }
                .image-preview { max-width: 300px; max-height: 200px; }
                table { width: 100%; border-collapse: collapse; margin: 10px 0; }
                th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                th { background-color: #f2f2f2; }
            </style>
        </head>
        <body>
        """
        
        # 标题和统计信息
        ious = [r['iou'] for r in self.results]
        total_count = len(self.results)
        avg_iou = np.mean(ious) if ious else 0
        success_count = sum(1 for iou in ious if iou >= 0.4)
        success_rate = success_count / total_count * 100 if total_count > 0 else 0
        
        html_content += f"""
        <div class="header">
            <h1>IoU验证结果详细报告</h1>
            <p>生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="stats">
            <h2>总体统计</h2>
            <ul>
                <li>总样本数: {total_count}</li>
                <li>平均IoU: {avg_iou:.4f}</li>
                <li>成功率 (IoU≥0.4): {success_rate:.1f}% ({success_count}/{total_count})</li>
                <li>最高IoU: {max(ious):.4f}</li>
                <li>最低IoU: {min(ious):.4f}</li>
            </ul>
        </div>
        """
        
        # 详细结果表格
        html_content += """
        <h2>详细结果</h2>
        <table>
            <tr>
                <th>序号</th>
                <th>IoU值</th>
                <th>状态</th>
                <th>图像尺寸</th>
                <th>检测框数</th>
                <th>预览</th>
            </tr>
        """
        
        # 按IoU排序
        sorted_results = sorted(self.results, key=lambda x: x['iou'], reverse=True)
        
        for i, result in enumerate(sorted_results[:50]):  # 限制显示前50个结果
            status = "成功" if result['iou'] >= result.get('iou_threshold', 0.4) else "失败"
            status_class = "success" if status == "成功" else "failure"
            
            work_size = result.get('work_size', ['N/A', 'N/A'])
            cache_boxes = result.get('cache_boxes', 'N/A')
            
            # 尝试获取相对路径用于图片显示
            img_path = result.get('image_path', '')
            rel_path = Path(img_path).name if img_path else 'N/A'
            
            html_content += f"""
            <tr class="{status_class}">
                <td>{i+1}</td>
                <td>{result['iou']:.4f}</td>
                <td>{status}</td>
                <td>{work_size[0]} × {work_size[1]}</td>
                <td>{cache_boxes}</td>
                <td>{rel_path}</td>
            </tr>
            """
        
        html_content += """
        </table>
        </body>
        </html>
        """
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"详细HTML报告已保存到: {save_path}")

def main():
    """主函数：运行完整的IoU可视化分析"""
    print("开始IoU可视化分析...")
    
    analyzer = IoUVisualizationAnalyzer()
    
    if not analyzer.results:
        print("未找到IoU验证结果，请确保outputs目录中有verification_*_IoU*.json文件")
        return
    
    # 生成各种分析图表
    print("\n1. 生成IoU分布图...")
    analyzer.generate_iou_distribution_plot("outputs/iou_analysis_distribution.png")
    
    print("\n2. 生成详细对比图...")
    analyzer.generate_detailed_comparison(6, "outputs/iou_analysis_detailed_comparison.png")
    
    print("\n3. 生成性能分析图...")
    analyzer.generate_performance_analysis("outputs/iou_analysis_performance.png")
    
    print("\n4. 导出HTML详细报告...")
    analyzer.export_detailed_report("outputs/iou_detailed_report.html")
    
    print("\n✅ IoU可视化分析完成！")
    print("生成的文件:")
    print("- outputs/iou_analysis_distribution.png (IoU分布分析)")
    print("- outputs/iou_analysis_detailed_comparison.png (样本详细对比)")
    print("- outputs/iou_analysis_performance.png (性能分析)")
    print("- outputs/iou_detailed_report.html (详细HTML报告)")

if __name__ == "__main__":
    main()
