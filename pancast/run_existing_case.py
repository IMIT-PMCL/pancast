# -*- coding: utf-8 -*-
"""
已有 Image + Mask 的单病例报告生成入口。
适合这种目录结构：
  ./data\Image\600492771\Image_A.nii.gz
  ./data\Image\600492771\Image_V.nii.gz
  ./data\Mask\600492771\*.nii.gz

示例：
  python run_existing_case.py --patient-id 600492771 --base-dir ./data --output-root ./data\test_output
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


# 避免部分 Windows 环境 MKL/OpenMP 冲突
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _norm_path(x: str | None) -> str | None:
    if x is None:
        return None
    return str(Path(x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用已经存在的 Image/Mask 直接生成单病例报告")
    parser.add_argument("--patient-id", required=True, help="病例 ID，例如 600492771")
    parser.add_argument("--base-dir", default=r"./data", help=r"项目根目录，默认 ./data")
    parser.add_argument("--image-root", default=None, help=r"Image 根目录，默认 {base-dir}\Image")
    parser.add_argument("--mask-root", default=None, help=r"Mask 根目录，默认 {base-dir}\Mask")
    parser.add_argument("--meta-root", default=None, help=r"Meta 根目录，默认 {base-dir}\Meta")
    parser.add_argument("--output-root", default=None, help=r"输出目录，默认 {base-dir}\test_output")
    parser.add_argument("--no-diagnosis-llm", action="store_true", help="诊断意见不用 LLM，只用规则兜底。当前 process_case 默认仍会调用 LLM，本参数仅预留。")
    parser.add_argument("--open-ln-rules", action="store_true", help="打开规则法淋巴结站位。不推荐常规使用。")
    parser.add_argument("--skip-extra-vl", action="store_true", help="跳过 Ollama-VL 胰外识别。适合只测试血管/肿瘤主报告。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    image_root = Path(args.image_root) if args.image_root else base_dir / "Image"
    mask_root = Path(args.mask_root) if args.mask_root else base_dir / "Mask"
    meta_root = Path(args.meta_root) if args.meta_root else base_dir / "Meta"
    output_root = Path(args.output_root) if args.output_root else base_dir / "test_output"

    # 必须在导入 config.paths / process_case 前设置环境变量
    os.environ["REPORT_BASE_DIR"] = str(base_dir)
    os.environ["REPORT_IMAGE_DIR"] = str(image_root)
    os.environ["REPORT_MASK_DIR"] = str(mask_root)
    os.environ["REPORT_META_DIR"] = str(meta_root)
    os.environ["REPORT_OUTPUT_DIR"] = str(output_root)
    os.environ["REPORT_ENABLE_LN_STATION_RULES"] = "1" if args.open_ln_rules else "0"

    if args.skip_extra_vl:
        os.environ["REPORT_SKIP_EXTRA_PANCREATIC_VL"] = "1"

    case_image_dir = image_root / args.patient_id
    case_mask_dir = mask_root / args.patient_id
    image_a = case_image_dir / "Image_A.nii.gz"
    image_v = case_image_dir / "Image_V.nii.gz"

    print("=" * 100)
    print(f"patient_id      : {args.patient_id}")
    print(f"REPORT_BASE_DIR : {base_dir}")
    print(f"REPORT_IMAGE_DIR: {image_root}")
    print(f"REPORT_MASK_DIR : {mask_root}")
    print(f"REPORT_OUTPUT_DIR: {output_root}")
    print("=" * 100)

    missing = []
    for p in [image_a, image_v, case_mask_dir]:
        if not p.exists():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError("以下输入不存在：\n" + "\n".join(missing))

    from pipeline.process_case import process_case

    structured_report, text_report, impression_text, final_report = process_case(args.patient_id)

    print("\n处理完成。输出位置：")
    print(f"结构化 JSON: {output_root / 'structured' / (args.patient_id + '.json')}")
    print(f"最终 TXT   : {output_root / 'text' / (args.patient_id + '.txt')}")
    print(f"调试 JSON  : {output_root / 'debug' / (args.patient_id + '_features.json')}")
    print("\n===== 最终报告预览 =====")
    print(final_report)


if __name__ == "__main__":
    main()
