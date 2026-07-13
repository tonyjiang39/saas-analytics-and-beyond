# -*- coding: utf-8 -*-
"""
SaaS Customer Analytics Platform — 统一入口
直接运行：python main.py
自动完成：生成模拟数据 → 运行全部 6 个分析模块 → 生成 Word 报告
"""
import subprocess
import sys
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODULES = [
    "metrics_engine.py",
    "ab_engine.py",
    "customer_segmentation.py",
    "strategy_engine.py",
    "evaluation_engine.py",
    "data_quality.py",
]


def run_script(script_name, description=""):
    filepath = os.path.join(BASE_DIR, script_name)
    print(f"\n{'='*60}")
    print(f"  {description or 'Running: ' + script_name}")
    print(f"{'='*60}\n")
    result = subprocess.run(
        [sys.executable, filepath],
        cwd=BASE_DIR,
        text=True,
        encoding="utf-8"
    )
    if result.returncode != 0:
        print(f"\n  [FAILED] {script_name} (exit code: {result.returncode})")
        return False
    return True


def generate_report():
    print(f"\n{'='*60}")
    print(f"  生成 Word 报告")
    print(f"{'='*60}\n")
    from report_generator import ReportGenerator
    gen = ReportGenerator(BASE_DIR)
    path = gen.generate()
    print(f"\n  报告路径：{path}")
    return path


def main():
    print()
    print("=" * 54)
    print("  SaaS Customer Analytics Platform")
    print("=" * 54)

    total_steps = 1 + len(MODULES) + 1
    step = 0

    step += 1
    if not run_script("generate_data.py", f"[{step}/{total_steps}] 生成模拟数据"):
        print("\n数据生成失败，终止运行。")
        return

    all_ok = True
    for module_file in MODULES:
        step += 1
        if not run_script(module_file, f"[{step}/{total_steps}] {module_file}"):
            all_ok = False

    if all_ok:
        print("\n" + "=" * 54)
        print("  全部 6 个分析模块运行完成！")
        print("=" * 54)

        step += 1
        print(f"\n{'='*60}")
        print(f"  [{step}/{total_steps}] 生成 Word 报告")
        print(f"{'='*60}")
        generate_report()

        print("\n" + "=" * 54)
        print("  全部完成！")
        print("=" * 54)
    else:
        print("\n部分模块失败，跳过报告生成。")
        sys.exit(1)


if __name__ == "__main__":
    main()
