from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate report only from existing Image/Mask/Meta.")
    parser.add_argument("--patient-id", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--mask-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--llm-api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "Kimi-K2.6"))
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    output_root = Path(args.output_root)

    os.environ["LLM_BASE_URL"] = args.llm_base_url
    os.environ["LLM_API_KEY"] = args.llm_api_key
    os.environ["LLM_MODEL"] = args.llm_model
    os.environ["REPORT_BASE_DIR"] = str(base_dir)
    os.environ["REPORT_IMAGE_DIR"] = str(base_dir / "Image")
    os.environ["REPORT_META_DIR"] = str(base_dir / "Meta")
    os.environ["REPORT_MASK_DIR"] = str(Path(args.mask_root))
    os.environ["REPORT_OUTPUT_DIR"] = str(output_root)
    os.environ["REPORT_USE_DIAGNOSIS_LLM"] = "1"

    output_root.mkdir(parents=True, exist_ok=True)

    # Import after REPORT_* env vars are set. config.paths resolves paths at import time.
    from pipeline.process_case import process_case

    _, _, _, final_report = process_case(args.patient_id)
    print(final_report)


if __name__ == "__main__":
    main()
