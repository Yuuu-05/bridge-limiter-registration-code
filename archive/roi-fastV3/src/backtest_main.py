from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Tuple

from src import config
from src.pipeline.pipeline import build_session, process_one
from src.utils.file_utils import find_ply_files, find_png_in_same_dir


def get_log_source_filename(ply_path: str) -> str:
    try:
        current_folder = os.path.basename(os.path.dirname(ply_path))
        parent_folder = os.path.basename(os.path.dirname(os.path.dirname(ply_path)))
        return f"{parent_folder}_{current_folder}"
    except Exception:
        return os.path.splitext(os.path.basename(ply_path))[0]


def parse_status_string(status: str) -> Tuple[float, str]:
    try:
        parts = status.split("_")
        iou_value = float(parts[-1])
        judgment = "Pass" if "VERIFIED" in status else "Fail"
        return iou_value, judgment
    except (ValueError, IndexError):
        return 0.0, "Unknown"


def _manual_judgement_enabled(status: str) -> bool:
    if status.startswith("SKIPPED") or status.startswith("REG_FAILED"):
        return False
    return bool(getattr(config, "VISUALIZATION_ENABLED", False))


def main() -> None:
    log_file_path = (
        config.PROJECT_ROOT
        / f"backtest_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    log_header = [
        "时间戳",
        "文件名",
        f"yolo交并比(>= {config.IOU_THRESHOLD:.2f} Pass)",
        "yolo判断结果",
        "RMSE",
        "Fitness",
        "人工判断结果",
        "处理时间",
    ]

    try:
        with open(log_file_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(log_header)
        print(f"✅ 日志文件 '{log_file_path}' 已成功初始化。")
    except IOError as exc:
        print(f"❌ 严重错误: 无法写入日志文件! 错误: {exc}")
        return

    print("\n--- 步骤 1: 构建 Session ---")
    session = build_session()

    source_ply_files = find_ply_files(config.SOURCE_DATA)
    if not source_ply_files:
        print("未找到任何源点云，退出。")
        return

    print(f"    > 共发现 {len(source_ply_files)} 个源点云，开始回测。")

    for index, ply_path in enumerate(source_ply_files, start=1):
        rel_path = os.path.relpath(ply_path)
        print("\n" + "=" * 40)
        print(f"处理文件 ({index}/{len(source_ply_files)}): {rel_path}")
        print("=" * 40)

        log_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_source_file = get_log_source_filename(ply_path)

        png_path = find_png_in_same_dir(ply_path)
        if not png_path or not Path(png_path).exists():
            print("    ⚠️ 未找到对应的 PNG 图像，跳过。")
            continue

        try:
            result = process_one(ply_path, session)
        except Exception as exc:
            print(f"    ❌ 处理文件 {rel_path} 时发生严重错误: {exc}")
            import traceback

            traceback.print_exc()
            row = [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                log_source_file,
                "ERROR",
                "ERROR",
                "ERROR",
                "ERROR",
                "ERROR",
                "ERROR",
            ]
            with open(log_file_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(row)
            continue

        status = result.status
        processing_time = round(
            result.time_inference + result.time_registration + result.time_verification,
            2,
        )
        yolo_iou, yolo_judgment = parse_status_string(status)

        print("\n--- 结果汇总 ---")
        print(f"  核心处理耗时: {processing_time:.2f} s")
        print(f"  YOLO 判断: {yolo_judgment} (IoU: {yolo_iou:.4f})")
        print(f"  最终 Fitness: {result.fitness:.4f}")
        print(f"  最终 RMSE: {result.rmse:.5f} m")

        manual_judgment = "N/A"
        if _manual_judgement_enabled(status):
            while True:
                choice = input(
                    "\n>>> 请对最终配准结果进行人工判断 (y = Pass, n = Fail): "
                ).strip().lower()
                if choice == "y":
                    manual_judgment = "Pass"
                    break
                if choice == "n":
                    manual_judgment = "Fail"
                    break
                print("    ⚠️ 无效输入，请输入 'y' 或 'n'。")

        row = [
            log_timestamp,
            log_source_file,
            f"{yolo_iou:.4f}",
            yolo_judgment,
            f"{result.rmse:.5f}",
            f"{result.fitness:.4f}",
            manual_judgment,
            f"{processing_time:.2f}",
        ]

        with open(log_file_path, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(row)
        print("    > 日志条目已记录。")

    print(f"\n🎉 全部文件处理完毕！日志已保存至 '{log_file_path}'。")


if __name__ == "__main__":
    main()
