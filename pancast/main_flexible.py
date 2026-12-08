from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# 固定 Hugging Face 缓存目录
os.environ["HF_HOME"] = r"./data\model\hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"./data\model\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"./data\model\hf_cache\transformers"

import argparse
from typing import Optional

from dicom_preprocess import process_case_dicom_from_case_root
from totalsegmentator_runner import run_totalseg_for_case
from vessel_seg import run_nnunet_for_case
from pipeline.process_case import process_case


DEFAULT_DICOM_ROOT = r"./data\DICOM"
DEFAULT_IMAGE_ROOT = r"./data\Image"
DEFAULT_META_ROOT = r"./data\Meta"
DEFAULT_DEBUG_ROOT = r"./data\Debug"
DEFAULT_MASK_ROOT = r"./data\Mask"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="单病例完整流程：DICOM预处理 -> TotalSegmentator -> nnU-Net -> 结构化报告"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--case-root-dir",
        type=str,
        help=r"单个病例的 DICOM 总目录，例如 ./data\DICOM\EXAMPLE_CASE_001",
    )
    group.add_argument(
        "--patient-id",
        type=str,
        help="病例 ID。传入后会自动与 dicom-root 拼接成病例目录。",
    )

    parser.add_argument(
        "--dicom-root",
        type=str,
        default=DEFAULT_DICOM_ROOT,
        help=f"DICOM 总根目录，默认: {DEFAULT_DICOM_ROOT}",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default=DEFAULT_IMAGE_ROOT,
        help=f"NIfTI 输出根目录，默认: {DEFAULT_IMAGE_ROOT}",
    )
    parser.add_argument(
        "--meta-root",
        type=str,
        default=DEFAULT_META_ROOT,
        help=f"元信息输出根目录，默认: {DEFAULT_META_ROOT}",
    )
    parser.add_argument(
        "--debug-root",
        type=str,
        default=DEFAULT_DEBUG_ROOT,
        help=f"调试信息输出根目录，默认: {DEFAULT_DEBUG_ROOT}",
    )
    parser.add_argument(
        "--mask-root",
        type=str,
        default=DEFAULT_MASK_ROOT,
        help=f"Mask 输出根目录，默认: {DEFAULT_MASK_ROOT}",
    )

    parser.add_argument(
        "--skip-totalseg",
        action="store_true",
        help="跳过 TotalSegmentator。适合器官 mask 已经存在时使用。",
    )
    parser.add_argument(
        "--skip-nnunet",
        action="store_true",
        help="跳过 nnU-Net。适合血管/肿瘤 mask 已经存在时使用。",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="减少终端打印。",
    )

    return parser.parse_args()


def resolve_case_root(case_root_dir: Optional[str], patient_id: Optional[str], dicom_root: str) -> str:
    if case_root_dir:
        return os.path.normpath(case_root_dir)
    if patient_id:
        return os.path.normpath(os.path.join(dicom_root, patient_id))
    raise ValueError("必须提供 --case-root-dir 或 --patient-id")


def ensure_exists(path_str: str, desc: str) -> None:
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"{desc}不存在: {path_str}")


def print_if_needed(message: str, quiet: bool) -> None:
    if not quiet:
        print(message)


def main() -> None:
    args = parse_args()

    case_root_dir = resolve_case_root(args.case_root_dir, args.patient_id, args.dicom_root)
    ensure_exists(case_root_dir, "病例 DICOM 总目录")

    print_if_needed("=" * 100, args.quiet)
    print_if_needed(f"开始处理病例总目录: {case_root_dir}", args.quiet)

    patient_id, image_a_path, image_v_path, case_meta = process_case_dicom_from_case_root(
        case_root_dir=case_root_dir,
        image_output_root=args.image_root,
        meta_output_root=args.meta_root,
        debug_output_root=args.debug_root,
    )

    print_if_needed("\nDICOM 预处理完成", args.quiet)
    print_if_needed(f"patient_id: {patient_id}", args.quiet)
    print_if_needed(f"image_a_path: {image_a_path}", args.quiet)
    print_if_needed(f"image_v_path: {image_v_path}", args.quiet)

    if not args.skip_totalseg:
        run_totalseg_for_case(
            patient_id=patient_id,
            image_root=args.image_root,
            mask_root=args.mask_root,
        )
        print_if_needed("\nTotalSegmentator 完成", args.quiet)
    else:
        print_if_needed("\n已跳过 TotalSegmentator", args.quiet)

    if not args.skip_nnunet:
        run_nnunet_for_case(
            patient_id=patient_id,
            image_root=args.image_root,
            mask_root=args.mask_root,
            trainer="nnUNetTrainerV2",
            model="3d_fullres",
            fold="0",
            checkpoint="model_best",
        )
        print_if_needed("\n血管肿瘤分割 完成", args.quiet)
    else:
        print_if_needed("\n已跳过 nnU-Net", args.quiet)

    structured_report, text_report, impression_text, final_report = process_case(patient_id)

    print("处理完成")
    print("\n===== 结构化报告 =====")
    print(structured_report)
    print("\n===== 影像描述 =====")
    print(text_report)
    print("\n===== 诊断意见 =====")
    print(impression_text)
    print("\n===== 最终报告 =====")
    print(final_report)


if __name__ == "__main__":
    main()