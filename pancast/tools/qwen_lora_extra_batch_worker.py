
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read_patient_list(path: str) -> list[str]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            items.append(Path(s).name)
    return items


def _json_default(obj):
    try:
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
    except Exception:
        pass
    return str(obj)


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch Qwen-VL+LoRA extra-pancreatic inference with one model load per chunk")
    ap.add_argument("--patient-list", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--mask-root", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--chunk-index", type=int, required=True, help="0-based chunk index")
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--model", default=os.environ.get("EXTRA_PANCREATIC_QWEN_MODEL", "./models/Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--adapter", default=os.environ.get("EXTRA_PANCREATIC_QWEN_LORA_ADAPTER", "./models/qwen_lora/final_lora_adapter"))
    ap.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("EXTRA_PANCREATIC_QWEN_MAX_NEW_TOKENS", "512")))
    ap.add_argument("--min-pixels", type=int, default=3136)
    ap.add_argument("--max-pixels", type=int, default=262144)
    args = ap.parse_args()

    os.environ["REPORT_BASE_DIR"] = args.base_dir
    os.environ["REPORT_IMAGE_DIR"] = str(Path(args.base_dir) / "Image")
    os.environ["REPORT_MASK_DIR"] = args.mask_root
    os.environ["REPORT_META_DIR"] = str(Path(args.base_dir) / "Meta")
    os.environ["REPORT_OUTPUT_DIR"] = args.output_root
    os.environ["EXTRA_PANCREATIC_VL_BACKEND"] = "qwen_lora"

    from extra_pancreatic_predictor import (
        MAX_LLM_IMAGES,
        QWEN_LORA_ADAPTER,
        QWEN_LORA_MODEL,
        _apply_simple_mask_fallbacks,
        _convert_qwen_lora_json,
        _empty_result,
        _filter_unreliable_extra_items_with_mask_support,
        _save_extra_pancreatic_montages,
    )
    from tools.qwen_lora_extra_infer import PROMPT, extract_json, load_qwen
    import torch
    from qwen_vl_utils import process_vision_info

    all_patients = _read_patient_list(args.patient_list)
    start = args.chunk_index * args.chunk_size
    end = min(len(all_patients), start + args.chunk_size)
    patients = all_patients[start:end]
    if not patients:
        print(f"empty chunk index={args.chunk_index}, total={len(all_patients)}")
        return 0

    sidecar_dir = Path(args.output_root) / "extra_qwen_batch"
    status_dir = Path(args.output_root) / "status_extra_qwen_batch"
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    status_dir.mkdir(parents=True, exist_ok=True)

    print(f"patients_total={len(all_patients)} chunk_index={args.chunk_index} chunk_size={args.chunk_size} cases={len(patients)}")
    print(f"model={args.model}")
    print(f"adapter={args.adapter}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    sys.stdout.flush()

    t_load = time.perf_counter()
    processor, model = load_qwen(args.model, args.adapter, args.min_pixels, args.max_pixels)
    print(f"model_loaded_sec={time.perf_counter() - t_load:.2f}")
    sys.stdout.flush()

    ok = 0
    failed = 0
    for idx, pid in enumerate(patients, 1):
        t0 = time.perf_counter()
        image_v_path = Path(args.base_dir) / "Image" / pid / "Image_V.nii.gz"
        result = _empty_result(str(image_v_path))
        try:
            if not image_v_path.exists():
                raise FileNotFoundError(str(image_v_path))
            montage_obj = _save_extra_pancreatic_montages(str(image_v_path))
            montage_paths = list(montage_obj.get("montage_paths", []) or [])[:MAX_LLM_IMAGES]
            if not montage_paths:
                raise RuntimeError("no montage paths generated")
            result["montage_paths"] = montage_paths
            result["mask_info"] = montage_obj.get("mask_info", {}) or {}

            message = [{
                "role": "user",
                "content": [{"type": "image", "image": str(Path(p))} for p in montage_paths] + [{"type": "text", "text": PROMPT}],
            }]
            text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info(message)
            inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            raw = processor.batch_decode(
                generated[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            llm_json = extract_json(raw)
            result["available"] = True
            result["method"] = "qwen_vl_lora_batch"
            result["model"] = args.model
            result["qwen_lora_adapter"] = args.adapter
            result["raw_response"] = raw
            result["llm_json"] = llm_json
            result.update(_convert_qwen_lora_json(llm_json))
            _apply_simple_mask_fallbacks(result, str(image_v_path))
            _filter_unreliable_extra_items_with_mask_support(result, str(image_v_path))
            result["quality_notes"] = ["Qwen-VL+LoRA batch worker ??????????????"]
            ok += 1
            (status_dir / f"{pid}.done").write_text("done\n", encoding="utf-8")
        except Exception as exc:
            result["available"] = False
            result["method"] = "qwen_vl_lora_batch"
            result["error"] = str(exc)
            failed += 1
            (status_dir / f"{pid}.failed").write_text(str(exc) + "\n", encoding="utf-8")
        result["runtime_sec"] = round(time.perf_counter() - t0, 2)
        result["patient_id"] = pid
        with open(sidecar_dir / f"{pid}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=_json_default)
        print(f"[{idx}/{len(patients)}] {pid} available={result.get('available')} sec={result.get('runtime_sec')} error={str(result.get('error',''))[:180]}")
        sys.stdout.flush()

    print(f"summary ok={ok} failed={failed} output={sidecar_dir}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
