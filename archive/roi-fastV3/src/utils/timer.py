# -*- coding: utf-8 -*-
"""
分阶段计时器 - 参考HybridPoint论文的评估标准
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class TimingStats:
    """单个阶段的计时统计"""
    stage_name: str
    samples: List[float] = field(default_factory=list)
    
    def add(self, duration: float) -> None:
        """添加一次计时"""
        self.samples.append(duration)
    
    @property
    def mean(self) -> float:
        """平均耗时"""
        return float(np.mean(self.samples)) if self.samples else 0.0
    
    @property
    def std(self) -> float:
        """标准差"""
        return float(np.std(self.samples)) if self.samples else 0.0
    
    @property
    def total(self) -> float:
        """总耗时"""
        return float(np.sum(self.samples)) if self.samples else 0.0
    
    @property
    def count(self) -> int:
        """样本数"""
        return len(self.samples)


@dataclass
class PipelineTimer:
    """
    流程计时器 - 参考HybridPoint论文的分阶段计时
    
    阶段划分：
    1. data_processing: 数据加载、预处理、下采样、ROI裁剪
    2. model_inference: YOLO推理
    3. pose_estimation: 点云配准算法
    4. verification: 配准结果验证
    """
    
    # 当前阶段的开始时间
    _stage_start: Optional[float] = None
    _current_stage: Optional[str] = None
    
    # 各阶段耗时
    data_processing_time: float = 0.0
    model_inference_time: float = 0.0
    pose_estimation_time: float = 0.0
    verification_time: float = 0.0
    
    def start_stage(self, stage_name: str) -> None:
        """开始一个阶段的计时"""
        if self._current_stage is not None:
            raise RuntimeError(f"Stage '{self._current_stage}' not ended before starting '{stage_name}'")
        self._current_stage = stage_name
        self._stage_start = time.perf_counter()
    
    def end_stage(self, stage_name: str) -> float:
        """结束一个阶段的计时，返回耗时"""
        if self._current_stage != stage_name:
            raise RuntimeError(f"Expected to end '{stage_name}' but current stage is '{self._current_stage}'")
        if self._stage_start is None:
            raise RuntimeError(f"Stage '{stage_name}' was not started")
        
        duration = time.perf_counter() - self._stage_start
        
        # 记录到对应的字段
        if stage_name == "data_processing":
            self.data_processing_time += duration
        elif stage_name == "model_inference":
            self.model_inference_time += duration
        elif stage_name == "pose_estimation":
            self.pose_estimation_time += duration
        elif stage_name == "verification":
            self.verification_time += duration
        
        self._current_stage = None
        self._stage_start = None
        return duration
    
    @property
    def total_time(self) -> float:
        """总耗时（不包括I/O和日志）"""
        return (
            self.data_processing_time +
            self.model_inference_time +
            self.pose_estimation_time +
            self.verification_time
        )
    
    def get_summary(self) -> Dict[str, float]:
        """获取计时摘要"""
        return {
            "data_processing": self.data_processing_time,
            "model_inference": self.model_inference_time,
            "pose_estimation": self.pose_estimation_time,
            "verification": self.verification_time,
            "total": self.total_time,
        }
    
    def reset(self) -> None:
        """重置所有计时"""
        self.data_processing_time = 0.0
        self.model_inference_time = 0.0
        self.pose_estimation_time = 0.0
        self.verification_time = 0.0
        self._current_stage = None
        self._stage_start = None


class GlobalTimingCollector:
    """全局计时统计收集器"""
    
    def __init__(self):
        self.stats: Dict[str, TimingStats] = {
            "data_processing": TimingStats("Data Processing"),
            "model_inference": TimingStats("Model Inference"),
            "pose_estimation": TimingStats("Pose Estimation"),
            "verification": TimingStats("Verification"),
            "total": TimingStats("Total Pipeline"),
        }
    
    def add_sample(self, timer: PipelineTimer) -> None:
        """添加一个样本的计时数据"""
        self.stats["data_processing"].add(timer.data_processing_time)
        self.stats["model_inference"].add(timer.model_inference_time)
        self.stats["pose_estimation"].add(timer.pose_estimation_time)
        self.stats["verification"].add(timer.verification_time)
        self.stats["total"].add(timer.total_time)
    
    def print_summary(self) -> None:
        """打印统计摘要（类似HybridPoint论文的格式）"""
        print("\n" + "=" * 70)
        print("                    Performance Statistics")
        print("                  (Similar to HybridPoint Eval)")
        print("=" * 70)
        
        if self.stats["total"].count == 0:
            print("No samples collected yet.")
            return
        
        print(f"\nTotal Samples: {self.stats['total'].count}")
        print("-" * 70)
        print(f"{'Stage':<25} {'Mean (s)':<12} {'Std (s)':<12} {'Total (s)':<12}")
        print("-" * 70)
        
        for key in ["data_processing", "model_inference", "pose_estimation", "verification", "total"]:
            stat = self.stats[key]
            print(f"{stat.stage_name:<25} {stat.mean:<12.4f} {stat.std:<12.4f} {stat.total:<12.2f}")
        
        print("-" * 70)
        
        # 计算百分比分布
        total_mean = self.stats["total"].mean
        if total_mean > 0:
            print("\nTime Distribution:")
            for key in ["data_processing", "model_inference", "pose_estimation", "verification"]:
                stat = self.stats[key]
                percentage = (stat.mean / total_mean) * 100
                print(f"  {stat.stage_name:<25} {percentage:>6.2f}%")
        
        print("=" * 70)
    
    def get_dict_summary(self) -> Dict[str, Dict[str, float]]:
        """获取字典格式的统计摘要"""
        return {
            key: {
                "mean": stat.mean,
                "std": stat.std,
                "total": stat.total,
                "count": stat.count,
            }
            for key, stat in self.stats.items()
        }


# 全局计时收集器实例
_global_collector: Optional[GlobalTimingCollector] = None


def get_global_collector() -> GlobalTimingCollector:
    """获取全局计时收集器"""
    global _global_collector
    if _global_collector is None:
        _global_collector = GlobalTimingCollector()
    return _global_collector


def reset_global_collector() -> None:
    """重置全局计时收集器"""
    global _global_collector
    _global_collector = GlobalTimingCollector()
