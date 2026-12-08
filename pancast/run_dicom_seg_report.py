from __future__ import annotations

import argparse
import os
from pathlib import Path

from dicom_llm_preprocess import DEFAULT_API_KEY, DEFAULT_BASE_URL, DEFAULT_MODELS, process_case_dicom_llm
from pipeline.process_case import process_case
from totalsegmentator_runner import run_totalseg_for_case
from vessel_seg import run_nnunet_for_case


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DICOM -> LLM-selected A/V NIfTI -> segmentation -> report.")
    p.add_argument("--case-root", required=True, help="One patient DICOM root. Read-only.")
    p.add_argument("--base-dir", required=True, help="Output data root containing Image/Meta/Debug.")
    p.add_argument("--output-root", required=True, help="Report output root.")
    p.add_argument("--mask-root", default=None, help="Mask output root. Defaults to {base-dir}/Mask_generated.")
    p.add_argument("--nnunet-root", default=None)
    p.add_argument("--models", default=",".join(DEFAULT_MODELS))
    p.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--llm-api-key", default=os.environ.get("LLM_API_KEY", DEFAULT_API_KEY))
    p.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "Kimi-K2.6"))
    p.add_argument("--llm-timeout", type=int, default=int(os.environ.get("LLM_TIMEOUT_SEC", "90")))
    p.add_argument("--thin-slice-max-mm", type=float, default=float(os.environ.get("DICOM_THIN_SLICE_MAX_MM", "2.0")))
    p.add_argument("--max-candidates", type=int, default=int(os.environ.get("DICOM_LLM_MAX_CANDIDATES", "24")))
    p.add_argument("--skip-dicom-preprocess", action="store_true")
    p.add_argument("--patient-id", default=None, help="Required only with --skip-dicom-preprocess.")
    p.add_argument("--skip-totalseg", action="store_true")
    p.add_argument("--skip-nnunet", action="store_true")
    p.add_argument("--skip-extra-vl", action="store_true")
    p.add_argument("--diagnosis-llm", action="store_true", default=True)
    p.add_argument("--no-diagnosis-llm", action="store_false", dest="diagnosis_llm")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    image_root = base_dir / "Image"
    meta_root = base_dir / "Meta"
    debug_root = base_dir / "Debug"
    mask_root = Path(args.mask_root) if args.mask_root else base_dir / "Mask_generated"
    output_root = Path(args.output_root)
    models = [x.strip() for x in args.models.split(",") if x.strip()]

    os.environ["LLM_BASE_URL"] = args.llm_base_url
    os.environ["LLM_API_KEY"] = args.llm_api_key
    os.environ["LLM_MODEL"] = args.llm_model
    os.environ["REPORT_BASE_DIR"] = str(base_dir)
    os.environ["REPORT_IMAGE_DIR"] = str(image_root)
    os.environ["REPORT_META_DIR"] = str(meta_root)
    os.environ["REPORT_MASK_DIR"] = str(mask_root)
    os.environ["REPORT_OUTPUT_DIR"] = str(output_root)
    os.environ["REPORT_USE_DIAGNOSIS_LLM"] = "1" if args.diagnosis_llm else "0"
    if args.nnunet_root:
        os.environ["REPORT_NNUNET_ROOT"] = str(Path(args.nnunet_root))
    if args.skip_extra_vl:
        os.environ["REPORT_SKIP_EXTRA_PANCREATIC_VL"] = "1"

    if args.skip_dicom_preprocess:
        if not args.patient_id:
            raise ValueError("--patient-id is required with --skip-dicom-preprocess")
        patient_id = args.patient_id
    else:
        patient_id, _, _, _ = process_case_dicom_llm(
            case_root_dir=args.case_root,
            image_output_root=str(image_root),
            meta_output_root=str(meta_root),
            debug_output_root=str(debug_root),
            models=models,
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            timeout=args.llm_timeout,
            thin_slice_max_mm=args.thin_slice_max_mm,
            max_candidates=args.max_candidates,
        )

    for p in [image_root / patient_id / "Image_A.nii.gz", image_root / patient_id / "Image_V.nii.gz"]:
        if not p.exists():
            raise FileNotFoundError(str(p))

    mask_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print(f"patient_id      : {patient_id}")
    print(f"base_dir        : {base_dir}")
    print(f"dicom_root      : {args.case_root}")
    print(f"mask_root       : {mask_root}")
    print(f"output_root     : {output_root}")
    print(f"nnunet_root     : {os.environ.get('REPORT_NNUNET_ROOT', '')}")
    print("=" * 100)

    if not args.skip_totalseg:
        run_totalseg_for_case(patient_id, str(image_root), str(mask_root), fast=False)
    else:
        print("[segmentation] skip TotalSegmentator")

    if not args.skip_nnunet:
        run_nnunet_for_case(patient_id, image_root=str(image_root), mask_root=str(mask_root))
    else:
        print("[segmentation] skip nnU-Net")

    _, _, _, final_report = process_case(patient_id)

    # Persist the report to output_root (prod freeze fix — upstream only printed it to stdout).
    report_dir = output_root / patient_id
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "report.txt"
    report_path.write_text(final_report if final_report is not None else "", encoding="utf-8")
    print(f"[report] written: {report_path}")

    print("\n===== final report preview =====")
    print(final_report)


if __name__ == "__main__":
    main()
