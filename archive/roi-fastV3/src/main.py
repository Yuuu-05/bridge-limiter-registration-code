# -*- coding: utf-8 -*-
from __future__ import annotations

import builtins
import io
import os
import sys
from pathlib import Path
from typing import List, Callable

from . import config
from .pipeline.pipeline import Result, build_session, process_one
from .utils.file_utils import find_ply_files
from .utils.timer import get_global_collector, reset_global_collector


def _is_pass(status: str) -> bool:
    return "VERIFIED" in status or "PASSED" in status


def _is_fail(status: str) -> bool:
    return "FAILED" in status


class _SilentStream(io.TextIOBase):
    def __init__(self, template) -> None:
        self._template = template

    @property
    def encoding(self) -> str:
        return getattr(self._template, "encoding", "utf-8")

    @property
    def errors(self) -> str:
        return getattr(self._template, "errors", "strict")

    def write(self, s: str) -> int:  # type: ignore[override]
        return len(s)

    def flush(self) -> None:  # type: ignore[override]
        return

    def isatty(self) -> bool:  # type: ignore[override]
        return False

    def fileno(self) -> int:  # type: ignore[override]
        if hasattr(self._template, "fileno"):
            return self._template.fileno()
        raise io.UnsupportedOperation("fileno")

    def writelines(self, lines) -> None:  # type: ignore[override]
        return


def _make_printer(target) -> Callable[..., None]:
    def _printer(*args, **kwargs) -> None:
        kwargs.setdefault("file", target)
        builtins.print(*args, **kwargs)

    return _printer


def main() -> None:
    simple_mode = bool(getattr(config, "SIMPLE_LOG_OUTPUT", False))

    original_stdout = sys.stdout
    printer: Callable[..., None]

    if simple_mode:
        sys.stdout = _SilentStream(original_stdout)
        printer = _make_printer(original_stdout)
    else:
        printer = builtins.print

    try:
        outputs_dir = Path("outputs")
        outputs_dir.mkdir(exist_ok=True)
        if not simple_mode:
            printer(f"输出目录已就绪: {outputs_dir.absolute()}")

        if not simple_mode:
            printer("\n--- 构建会话（Session） ---")
        session = build_session()

        source_ply_files = find_ply_files(config.SOURCE_DATA_ALL)
        if not source_ply_files:
            printer(f"未在 {config.SOURCE_DATA} 下找到任何 .ply 文件。")
            return

        total_files = len(source_ply_files)
        if not simple_mode:
            printer(f"共检测到 {total_files} 个源点云，开始逐一处理。")

        results: List[Result] = []
        passed_times = {"registration": 0.0, "inference": 0.0}
        failed_times = {"registration": 0.0, "inference": 0.0}

        for index, ply_path in enumerate(source_ply_files, start=1):
            rel_path = os.path.relpath(ply_path)
            header = f"处理文件 ({index}/{total_files}): {rel_path}"
            if simple_mode:
                printer(header)
            else:
                printer("\n" + "=" * 40)
                printer(header)
                printer("=" * 40)

            result = process_one(ply_path, session)
            results.append(result)

            if simple_mode:
                if result.status.startswith("SKIPPED") or result.status.startswith("REG_FAILED"):
                    printer(f"    状态: {result.status}")
                else:
                    printer(
                        "    YOLO识别到 {boxes} 个框 | 配准耗时: {reg:.3f}s | YOLO推理耗时: {inf:.3f}s | "
                        "Fitness: {fitness:.4f} | IoU: {iou:.4f}".format(
                            boxes=result.detections,
                            reg=result.time_registration,
                            inf=result.time_inference,
                            fitness=result.fitness,
                            iou=result.iou,
                        )
                    )
            else:
                printer(f"    状态: {result.status}")
                printer(
                    "    检测框数量: {boxes} | 配准耗时: {reg:.3f}s | 推理耗时: {inf:.3f}s | "
                    "Fitness: {fitness:.4f} | IoU: {iou:.4f}".format(
                        boxes=result.detections,
                        reg=result.time_registration,
                        inf=result.time_inference,
                        fitness=result.fitness,
                        iou=result.iou,
                    )
                )

            if _is_pass(result.status):
                passed_times["registration"] += result.time_registration
                passed_times["inference"] += result.time_inference
            elif _is_fail(result.status):
                failed_times["registration"] += result.time_registration
                failed_times["inference"] += result.time_inference

        printer("\n" + "=" * 30)
        printer("      处理完成总结报告")
        printer("=" * 30)

        if not results:
            printer("没有文件被处理。")
            return

        total_passed = sum(1 for r in results if _is_pass(r.status))
        total_failed = sum(1 for r in results if _is_fail(r.status))
        skipped_count = len(results) - total_passed - total_failed

        printer(f"总计处理文件: {len(results)}")
        printer(f"  - ✅ 通过: {total_passed}")
        printer(f"  - ⚠️ 失败: {total_failed}")
        printer(f"  - ⏭️ 跳过: {skipped_count}")
        printer("-" * 30)

        if total_passed > 0:
            printer("通过案例平均耗时:")
            printer(f"  - 配准: {passed_times['registration'] / total_passed:.4f} s")
            printer(f"  - YOLO 推理: {passed_times['inference'] / total_passed:.4f} s")

        if total_failed > 0:
            printer("\n⚠️ 失败案例平均耗时:")
            printer(f"  - 配准: {failed_times['registration'] / total_failed:.4f} s")
            printer(f"  - YOLO 推理: {failed_times['inference'] / total_failed:.4f} s")

        printer("-" * 30)
        printer("详细列表:")
        for res in results:
            status_detail = res.status
            if "IOU" in status_detail:
                try:
                    iou_val = float(status_detail.split("_")[-1])
                    status_tag = status_detail.split("_")[0]
                    if _is_pass(status_detail):
                        status_detail = f"✅ 通过 ({status_tag}, IoU: {iou_val:.4f})"
                    elif _is_fail(status_detail):
                        status_detail = f"⚠️ 失败 ({status_tag}, IoU: {iou_val:.4f})"
                except (ValueError, IndexError):
                    pass
            printer(f"  - {os.path.relpath(res.file)}: {status_detail}")
        printer("=" * 30)
        printer("\n🎉 全部文件处理完毕。\n")
        
        # 打印性能统计报告（参考HybridPoint论文格式）
        if getattr(config, "PRINT_PERFORMANCE_STATS", True) and results:
            printer("\n")
            # 计算分阶段统计
            total_data_proc = 0.0
            total_inference = 0.0
            total_registration = 0.0
            total_verification = 0.0
            
            valid_results = [r for r in results if not r.status.startswith("SKIPPED")]
            
            if valid_results:
                for r in valid_results:
                    # data_processing时间暂时用0（需要在pipeline中实现）
                    total_inference += r.time_inference
                    total_registration += r.time_registration
                    total_verification += r.time_verification
                
                n = len(valid_results)
                printer("=" * 70)
                printer("                    Performance Statistics")
                printer("=" * 70)
                printer(f"\nTotal Valid Samples: {n}")
                printer("-" * 70)
                printer(f"{'Stage':<25} {'Mean (s)':<12} {'Total (s)':<12}")
                printer("-" * 70)
                printer(f"{'Model Inference (YOLO)':<25} {total_inference/n:<12.4f} {total_inference:<12.2f}")
                printer(f"{'Pose Estimation':<25} {total_registration/n:<12.4f} {total_registration:<12.2f}")
                printer(f"{'Verification':<25} {total_verification/n:<12.4f} {total_verification:<12.2f}")
                total_time = total_inference + total_registration + total_verification
                printer(f"{'Total Pipeline':<25} {total_time/n:<12.4f} {total_time:<12.2f}")
                printer("-" * 70)
                
                # 百分比分布
                if total_time > 0:
                    printer("\nTime Distribution:")
                    printer(f"  {'Model Inference (YOLO)':<25} {(total_inference/total_time)*100:>6.2f}%")
                    printer(f"  {'Pose Estimation':<25} {(total_registration/total_time)*100:>6.2f}%")
                    printer(f"  {'Verification':<25} {(total_verification/total_time)*100:>6.2f}%")
                
                printer("=" * 70)
                printer("\n")
    finally:
        if simple_mode:
            sys.stdout = original_stdout


if __name__ == "__main__":
    main()
