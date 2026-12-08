from diagnosis.extract_impression_inputs import extract_impression_inputs
from diagnosis.impression_rules import (
    judge_primary_diagnosis,
    judge_stage_flags,
    collect_vessel_summary,
    build_metastasis_summary,
    build_incidental_summary,
)
from rag.retriever import retrieve_guidelines, retrieve_examples


def _join_cn(parts):
    parts = [p for p in parts if p]
    if not parts:
        return ""
    return "；".join(parts)


def generate_impression(structured_report, return_debug=False):
    info = extract_impression_inputs(structured_report)

    primary_dx = judge_primary_diagnosis(info)
    stage_flags = judge_stage_flags(info)
    vessel_names = collect_vessel_summary(info)
    metastasis_parts = build_metastasis_summary(info)
    incidental_parts = build_incidental_summary(info)

    retrieved_guidelines = retrieve_guidelines(info, top_k=3)
    retrieved_examples = retrieve_examples(info, top_k=2)

    opinion_parts = []

    # 1. 主诊断
    opinion_parts.append(primary_dx)

    # 2. 血管
    if vessel_names:
        opinion_parts.append("累及" + "、".join(vessel_names))

    # 3. 邻近侵犯
    if info.get("adrenal_invasion"):
        opinion_parts.append("病灶累及左侧肾上腺")

    # 4. 转移 / 晚期征象
    opinion_parts.extend(metastasis_parts)

    # 5. 偶发
    opinion_parts.extend(incidental_parts)

    text = _join_cn(opinion_parts)
    if text and not text.endswith("。"):
        text += "。"

    # 6. 结尾建议
    if stage_flags["metastatic"]:
        text += "请结合临床及其他检查，随诊。"
    elif stage_flags["advanced"]:
        text += "建议结合临床进一步评估。"

    if return_debug:
        debug_obj = {
            "impression_inputs": info,
            "primary_dx": primary_dx,
            "stage_flags": stage_flags,
            "retrieved_guidelines": retrieved_guidelines,
            "retrieved_examples": retrieved_examples,
            "final_impression": text,
        }
        return text, debug_obj

    return text