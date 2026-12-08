# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from openai import OpenAI


def _norm_text(text: object) -> str:
    if not isinstance(text, str):
        return ""
    return text.strip().rstrip("。；; ")


def _positive_item_text(item: object) -> Optional[str]:
    if not isinstance(item, dict):
        return None
    try:
        pred = int(item.get("pred", 0) or 0)
    except Exception:
        pred = 0
    text = _norm_text(item.get("text"))
    return text if pred == 1 and text else None


def _candidate_texts(extra_pancreatic_predictions: Dict) -> List[str]:
    candidates: List[str] = []
    for key in ["label_liver_mets", "label_ln", "label_ascites", "pancreatic_duct", "bile_duct"]:
        text = _positive_item_text(extra_pancreatic_predictions.get(key))
        if text and text not in candidates:
            candidates.append(text)
    for item in extra_pancreatic_predictions.get("extra_items", []) or []:
        text = _norm_text(item)
        if text and text not in candidates:
            candidates.append(text)
    return candidates


def _extract_json(text: str) -> Dict:
    raw = str(text or "").replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except Exception:
        matches = re.findall(r"\{[^{}]*\}", raw, re.S)
        for candidate in reversed(matches):
            try:
                return json.loads(candidate)
            except Exception:
                continue
    return {}


def _call_kimi(prompt: str) -> str:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "EMPTY").strip()
    model = os.getenv("LLM_MODEL", "Kimi-K2.6").strip()
    if not base_url or not model:
        raise ValueError("缺少 LLM_BASE_URL 或 LLM_MODEL")
    client = OpenAI(base_url=base_url, api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=400,
        messages=[
            {
                "role": "system",
                "content": "你是医学影像报告文本助手，只能输出严格 JSON，不要解释。",
            },
            {"role": "user", "content": prompt},
        ],
    )
    message = resp.choices[0].message
    text = message.content or ""
    if not text:
        dumped = message.model_dump()
        text = dumped.get("reasoning_content") or (dumped.get("provider_specific_fields") or {}).get("reasoning") or ""
    return str(text).strip()


def refine_extra_pancreatic_section(
    description_text: str,
    extra_pancreatic_predictions: Optional[Dict],
) -> Dict[str, object]:
    if not isinstance(extra_pancreatic_predictions, dict):
        return {"section_text": None, "raw_response": "", "error": "extra_pancreatic_predictions 为空"}

    candidates = _candidate_texts(extra_pancreatic_predictions)
    fallback = "；".join(candidates) if candidates else "未见明显异常"

    prompt = f"""
请根据 Qwen-VL+LoRA 的胰外情况结构化候选结果，整理正式报告中“4. 胰外情况”一节的正文。

要求：
1. 只写候选结果中 pred=1 且 text 明确的事实，不新增影像征象。
2. 语言为中文放射科报告风格，简洁自然。
3. 多个发现用中文分号连接。
4. 如果没有明确阳性，写“未见明显异常”。
5. 输出严格 JSON：{{"extra_pancreatic_text": "..."}}

当前原始影像描述：
{description_text}

Qwen-VL+LoRA 胰外候选：
{json.dumps(extra_pancreatic_predictions, ensure_ascii=False, indent=2)}
""".strip()

    try:
        raw = _call_kimi(prompt)
        obj = _extract_json(raw)
        text = _norm_text(obj.get("extra_pancreatic_text"))
        if (
            not text
            or text in {".", "...", "…"}
            or any(x in text for x in ["根据", "解释", "JSON", "候选结果"])
        ):
            text = fallback
        return {"section_text": text, "raw_response": raw, "error": "", "fallback_text": fallback}
    except Exception as exc:
        return {"section_text": fallback, "raw_response": "", "error": str(exc), "fallback_text": fallback}


def replace_extra_pancreatic_section(description_text: str, section_text: Optional[str]) -> str:
    text = str(description_text or "")
    section_text = _norm_text(section_text)
    if not section_text:
        return text
    replacement = "4. 胰外情况\n" + section_text + "。"
    pattern = r"4\.\s*胰外情况\s*\n.*$"
    if re.search(pattern, text, flags=re.S):
        return re.sub(pattern, replacement, text, flags=re.S)
    return text.rstrip() + "\n\n" + replacement
