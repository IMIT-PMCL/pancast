from __future__ import annotations

import argparse
import os
from pathlib import Path

from pipeline.process_case import process_case
from totalsegmentator_runner import run_totalseg_for_case
from vessel_seg import run_nnunet_for_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run segmentation from existing Image_A/Image_V, then generate report.")
    parser.add_argument("--patient-id", required=True)
    parser.add_argument("--base-dir", required=True, help="Root containing Image, Meta, Mask/output masks.")
    parser.add_argument("--output-root", required=True, help="Report output root.")
    parser.add_argument("--mask-root", default=None, help="Segmentation output mask root. Defaults to {base-dir}/Mask_generated.")
    parser.add_argument("--nnunet-root", default=None, help="nnU-Net root containing nnUNet_raw/preprocessed/trained_models.")
    parser.add_argument("--skip-totalseg", action="store_true")
    parser.add_argument("--skip-nnunet", action="store_true")
    parser.add_argument("--totalseg-fast", action="store_true")
    parser.add_argument("--diagnosis-llm", action="store_true", default=True)
    parser.add_argument("--no-diagnosis-llm", action="store_false", dest="diagnosis_llm")
    parser.add_argument("--skip-extra-vl", action="store_true")
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--llm-model", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    image_root = base_dir / "Image"
    meta_root = base_dir / "Meta"
    mask_root = Path(args.mask_root) if args.mask_root else base_dir / "Mask_generated"
    output_root = Path(args.output_root)

    if args.nnunet_root:
        os.environ["REPORT_NNUNET_ROOT"] = str(Path(args.nnunet_root))

    os.environ["REPORT_BASE_DIR"] = str(base_dir)
    os.environ["REPORT_IMAGE_DIR"] = str(image_root)
    os.environ["REPORT_MASK_DIR"] = str(mask_root)
    os.environ["REPORT_META_DIR"] = str(meta_root)
    os.environ["REPORT_OUTPUT_DIR"] = str(output_root)
    os.environ["REPORT_USE_DIAGNOSIS_LLM"] = "1" if args.diagnosis_llm else "0"
    if args.skip_extra_vl:
        os.environ["REPORT_SKIP_EXTRA_PANCREATIC_VL"] = "1"
    if args.llm_base_url:
        os.environ["LLM_BASE_URL"] = args.llm_base_url
    if args.llm_api_key:
        os.environ["LLM_API_KEY"] = args.llm_api_key
    if args.llm_model:
        os.environ["LLM_MODEL"] = args.llm_model

    for p in [image_root / args.patient_id / "Image_A.nii.gz", image_root / args.patient_id / "Image_V.nii.gz"]:
        if not p.exists():
            raise FileNotFoundError(str(p))

    mask_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print(f"patient_id       : {args.patient_id}")
    print(f"image_root       : {image_root}")
    print(f"generated masks  : {mask_root}")
    print(f"report output    : {output_root}")
    print(f"nnUNet root      : {os.environ.get('REPORT_NNUNET_ROOT', '')}")
    print("=" * 100)

    if not args.skip_totalseg:
        run_totalseg_for_case(args.patient_id, str(image_root), str(mask_root), fast=args.totalseg_fast)
    else:
        print("[segmentation] skip TotalSegmentator")

    if not args.skip_nnunet:
        run_nnunet_for_case(args.patient_id, image_root=str(image_root), mask_root=str(mask_root))
    else:
        print("[segmentation] skip nnU-Net")

    structured_report, text_report, impression_text, final_report = process_case(args.patient_id)
    print("\n===== final report preview =====")
    print(final_report)


if __name__ == "__main__":
    main()
