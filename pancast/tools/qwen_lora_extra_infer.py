# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


PROMPT = """
你是腹部增强CT辅助判读模型。请根据门静脉期腹部CT montage图像判断胰腺癌相关胰外情况。

只输出一个严格 JSON 对象，不要 Markdown，不要解释，不要输出思考过程。
JSON 必须包含 6 个字段：
1. liver_metastasis
2. ascites
3. lymph_node_enlargement
4. bile_duct_dilation
5. pancreatic_duct_abnormality
6. adrenal_lesion

每个字段的值必须是对象，包含：
- status: positive / suspicious / negative / not_evaluable，或者 1 / -1 / 0
- confidence: 0 到 1
- evidence: 中文影像依据；阴性时可简短写“未见”

不要把没有明确依据的可疑发现写成阳性。
""".strip()


def extract_json(text: str):
    raw = str(text or "").replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            return json.loads(match.group(0))
    raise ValueError(f"无法解析 JSON: {raw[:1000]}")


def load_qwen(model_path: str, adapter_path: str, min_pixels: int, max_pixels: int):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor_path = adapter_path if Path(adapter_path, "tokenizer_config.json").exists() else model_path
    processor = AutoProcessor.from_pretrained(
        processor_path,
        trust_remote_code=True,
        local_files_only=True,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path, local_files_only=True)
    model.eval()
    return processor, model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--min-pixels", type=int, default=3136)
    parser.add_argument("--max-pixels", type=int, default=262144)
    args = parser.parse_args()

    for image_path in args.images:
        if not Path(image_path).exists():
            raise FileNotFoundError(image_path)

    import torch
    from qwen_vl_utils import process_vision_info

    processor, model = load_qwen(args.model, args.adapter, args.min_pixels, args.max_pixels)
    message = [
        {
            "role": "user",
            "content": [{"type": "image", "image": str(Path(p))} for p in args.images]
            + [{"type": "text", "text": PROMPT}],
        }
    ]
    text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(message)
    inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    raw = processor.batch_decode(
        generated[:, inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    pred_json = extract_json(raw)
    print(json.dumps({"raw_response": raw, "pred_json": pred_json}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"qwen_lora_extra_infer failed: {exc}", file=sys.stderr)
        raise
