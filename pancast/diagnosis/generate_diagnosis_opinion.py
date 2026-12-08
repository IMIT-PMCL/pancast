import json
import os
import re
from typing import Dict, List, Optional

from openai import OpenAI


SYSTEM_PROMPT = """
你是一名用于胰腺CT结构化报告生成的医学文本助手，任务是根据“当前病例影像描述”生成“诊断意见”。

你的职责是：
1. 仅根据“当前病例影像描述”中已经明确出现的事实，归纳生成诊断意见。
2. 参考提供的指南摘要与院内历史病例写法，学习归纳逻辑和措辞风格。
3. 输出简洁、规范、符合中文医学报告习惯的诊断意见。

必须严格遵守以下规则：
1. 不得新增当前病例影像描述中未明确出现的阳性征象。
2. 不得将“关系密切”“粘连”“相邻”自动升级为“明确侵犯”或“浸润”，除非影像描述中已经明确写出“侵犯”或“累及”。
3. 不得凭空补充分期、可切除性、病理结果、治疗建议、实验室结果。
4. 不得把院内历史病例中的具体事实挪用到当前病例。
5. 指南摘要和历史病例仅用于帮助你归纳和选择措辞，不能作为当前病例的新事实来源。
6. 若影像描述支持不足，应使用“考虑”“提示”“首先考虑”“倾向”等审慎表述。
7. 输出只写诊断意见正文，不要解释理由，不要分点，不要加标题。

输出风格要求：
1. 语言精炼，像正式医学影像报告中的诊断意见。
2. 优先概括主病变性质，再概括血管、邻近结构、转移及其他重要伴随征象。
3. 诊断意见中，主病变性质判断应优先于血管受累表述。通常先写“首先考虑胰腺导管腺癌”等主判断，再写明确到具体血管名称的伴随征象。
4. 不重复影像描述中的全部细节，只做临床归纳。

绝对禁止输出以下内容：
1. “根据当前病例影像描述……”
2. “生成的诊断意见如下……”
3. “注意：此输出遵循……”
4. 对规则、提示词、生成过程的解释
5. 任何元话语、说明性文字、免责声明标题

你的最终输出必须是可直接粘贴进正式报告中的“诊断意见”正文，只能是一段医学表述，不能出现任何说明性套话。
8. 不要使用“脾血管”“腹腔血管”等模糊集合词；必须写成具体血管名称，如“脾静脉”“脾动脉”“门静脉-肠系膜上静脉汇合处”等。
""".strip()


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = str(text).strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def _contains_any(text: str, keywords: List[str]) -> bool:
    return any(k in text for k in keywords)


def _split_description_segments(text: str) -> List[str]:
    text = normalize_text(text)
    parts = []
    for line in text.splitlines():
        for seg in re.split(r"[。；;\n]", line):
            seg = seg.strip()
            if seg:
                parts.append(seg)
    return parts


def _is_negative_segment(seg: str) -> bool:
    return any(w in seg for w in ["未见", "无明显", "未显示", "未发现", "未提示", "不支持"])


def _has_positive_ln(text: str) -> bool:
    for seg in _split_description_segments(text):
        if _is_negative_segment(seg):
            continue
        if any(k in seg for k in ["肿大淋巴结", "淋巴结转移", "转移性淋巴结"]):
            return True
        if "淋巴结" in seg and any(k in seg for k in ["短径", "长径", "增大", "肿大", "多发", "融合"]):
            return True
    return False


def _has_positive_adrenal_invasion(text: str) -> bool:
    for seg in _split_description_segments(text):
        if "肾上腺" not in seg or _is_negative_segment(seg):
            continue
        if any(k in seg for k in ["受累", "侵犯", "累及", "受侵", "浸润", "分界不清", "粘连"]):
            return True
    return False


def _has_positive_ascites(text: str) -> bool:
    for seg in _split_description_segments(text):
        if _is_negative_segment(seg):
            continue
        if any(k in seg for k in ["腹水", "腹腔积液", "盆腔积液", "少量积液"]):
            return True
    return False


def build_context_from_guidelines(guideline_items: List[Dict]) -> str:
    """
    兼容 guideline_rules.json
    优先使用 topic / guidance / wording
    """
    if not guideline_items:
        return "无"

    lines = []
    for i, item in enumerate(guideline_items, start=1):
        topic = normalize_text(item.get("topic", ""))
        category = normalize_text(item.get("category", ""))
        guidance = normalize_text(item.get("guidance", ""))
        wording = normalize_text(item.get("wording", ""))

        parts = [f"{i}."]

        if topic:
            parts.append(f"主题：{topic}")

        if guidance:
            parts.append(f"规则：{guidance}")

        if wording:
            parts.append(f"推荐表述：{wording}")

        if category:
            parts.append(f"类别：{category}")

        lines.append(" ".join(parts))

    return "\n".join(lines)


def build_context_from_examples(example_items: List[Dict]) -> str:
    """
    兼容 historical_cases_example.json
    优先使用 diagnosis_text，必要时附少量 description_text
    """
    if not example_items:
        return "无"

    lines = []
    for i, item in enumerate(example_items, start=1):
        diagnosis_text = normalize_text(item.get("diagnosis_text", ""))
        description_text = normalize_text(item.get("description_text", ""))
        location_code = normalize_text(item.get("location_code", ""))
        tags = item.get("tags", []) or []

        tag_text = "、".join([normalize_text(x) for x in tags[:6] if x])

        # 优先给模型看诊断意见本身，描述只保留短摘要
        if description_text:
            short_desc = description_text[:120]
            if len(description_text) > 120:
                short_desc += "..."
        else:
            short_desc = ""

        parts = [f"{i}."]

        if diagnosis_text:
            parts.append(f"诊断意见示例：{diagnosis_text}")

        if short_desc:
            parts.append(f"对应影像描述摘要：{short_desc}")

        if location_code or tag_text:
            meta_parts = []
            if location_code:
                meta_parts.append(f"部位编码={location_code}")
            if tag_text:
                meta_parts.append(f"标签={tag_text}")
            parts.append("；".join(meta_parts))

        lines.append(" ".join(parts))

    return "\n".join(lines)


def build_user_prompt(
    description_text: str,
    guideline_context: str,
    example_context: str,
    extra_pancreatic_context: str = ""
) -> str:
    description_text = normalize_text(description_text)
    guideline_context = normalize_text(guideline_context)
    example_context = normalize_text(example_context)
    extra_pancreatic_context = normalize_text(extra_pancreatic_context)
    if not extra_pancreatic_context:
        extra_pancreatic_context = "无"

    return f"""
当前病例影像描述：
{description_text}

相关指南摘要：
{guideline_context}

院内历史相似病例诊断意见示例：
{example_context}

Qwen-VL+LoRA 胰外情况结构化参考：
{extra_pancreatic_context}

请根据当前病例影像描述，参考上述指南摘要和院内历史写法，生成一段诊断意见。

再次强调：
1. 只能依据当前病例影像描述中的事实生成。
2. 指南摘要和历史病例仅用于帮助归纳和措辞，不能引入当前病例影像描述中没有的新事实。
3. Qwen-VL+LoRA 胰外情况结构化参考只作为当前病例胰外征象的候选依据；若参考中为 positive 且影像描述“胰外情况”中已出现对应表述，诊断意见应纳入这些重要胰外发现；若为 suspicious 或依据不足，请使用审慎措辞或不写入。
4. 若某结论证据不足，请使用审慎措辞，如“考虑”“提示”“首先考虑”“倾向”。
5. 不要输出分析过程，不要输出解释，不要分条，只输出最终诊断意见正文。
""".strip()


def build_extra_pancreatic_context(extra_pancreatic_predictions: Optional[Dict]) -> str:
    if not isinstance(extra_pancreatic_predictions, dict) or not extra_pancreatic_predictions:
        return ""
    keep = {
        "method": extra_pancreatic_predictions.get("method"),
        "model": extra_pancreatic_predictions.get("model"),
        "qwen_lora_adapter": extra_pancreatic_predictions.get("qwen_lora_adapter"),
        "label_liver_mets": extra_pancreatic_predictions.get("label_liver_mets"),
        "label_ln": extra_pancreatic_predictions.get("label_ln"),
        "label_ascites": extra_pancreatic_predictions.get("label_ascites"),
        "pancreatic_duct": extra_pancreatic_predictions.get("pancreatic_duct"),
        "bile_duct": extra_pancreatic_predictions.get("bile_duct"),
        "extra_items": extra_pancreatic_predictions.get("extra_items"),
    }
    return json.dumps(keep, ensure_ascii=False, indent=2)


def postprocess_opinion(text: str) -> str:
    text = normalize_text(text)
    if not text:
        return ""

    final_markers = [
        "最终诊断意见：",
        "最终诊断意见:",
        "最终输出：",
        "最终输出:",
        "诊断意见正文：",
        "诊断意见正文:",
    ]
    for marker in final_markers:
        if marker in text:
            text = text.rsplit(marker, 1)[-1].strip()

    prefixes = [
        "诊断意见：",
        "诊断意见:",
        "影像诊断：",
        "影像诊断:",
        "意见：",
        "意见:",
        "根据当前病例影像描述，参考指南摘要和院内历史写法，生成的诊断意见如下：",
        "根据当前病例影像描述生成的诊断意见如下：",
        "生成的诊断意见如下：",
        "诊断意见如下：",
        "如下：",
    ]
    for p in prefixes:
        if text.startswith(p):
            text = text[len(p):].strip()

    bad_markers = [
        "根据当前病例影像描述",
        "生成的诊断意见如下",
        "诊断意见如下",
        "注意：此输出遵循",
        "以下是诊断意见",
    ]
    for marker in bad_markers:
        if marker in text:
            text = text.split(marker, 1)[-1].strip()

    analysis_markers = [
        "让我",
        "我来",
        "分析",
        "当前病例影像描述",
        "结构化参考",
        "Qwen-VL",
        "可以看到",
        "提供的信息",
    ]
    if len(text) > 180 and any(marker in text for marker in analysis_markers):
        return ""

    text = re.sub(r"注意：.*", "", text)
    text = re.sub(r"说明：.*", "", text)
    text = re.sub(r"以下为.*", "", text)

    text = re.sub(r"[；;]{2,}", "；", text)
    text = re.sub(r"[，,]{2,}", "，", text)
    text = re.sub(r"[。\.]{2,}", "。", text)

    text = re.sub(r"\n+", " ", text).strip()
    text = text.rstrip("。；， ")

    if text:
        text += "。"

    if "请结合临床及其它检查，随访。" not in text:
        text += "请结合临床及其它检查，随访。"

    return text


def validate_opinion_against_description(
    description_text: str,
    opinion_text: str
) -> List[str]:
    description_text = normalize_text(description_text)
    opinion_text = normalize_text(opinion_text)

    warnings = []

    risk_checks = [
        {
            "label": "肝转移",
            "opinion_keywords": ["肝转移", "肝内转移", "肝内多发转移"],
            "description_keywords": ["肝转移", "肝内转移", "肝内多发转移", "转移瘤"],
        },
        {
            "label": "淋巴结转移",
            "opinion_keywords": ["淋巴结转移", "转移性淋巴结"],
            "description_keywords": ["肿大淋巴结", "淋巴结转移", "转移性淋巴结"],
        },
        {
            "label": "腹水/积液",
            "opinion_keywords": ["腹水", "腹腔积液", "腹腔少量积液"],
            "description_keywords": ["腹水", "腹腔积液", "少量积液", "腹腔少量积液"],
        },
        {
            "label": "肾上腺受累/侵犯",
            "opinion_keywords": ["肾上腺受累", "肾上腺侵犯", "累及左侧肾上腺", "累及右侧肾上腺"],
            "description_keywords": ["粘连左侧肾上腺", "粘连右侧肾上腺", "累及左侧肾上腺", "累及右侧肾上腺", "肾上腺受累", "肾上腺侵犯"],
        },
        {
            "label": "胰腺导管腺癌",
            "opinion_keywords": ["胰腺导管腺癌"],
            "description_keywords": ["低密度", "密度：低", "低强化", "渐进性强化", "乏血供", "胰腺占位", "实性"],
        },
        {
            "label": "不可切除/局部晚期",
            "opinion_keywords": ["不可切除", "局部晚期", "晚期胰腺癌"],
            "description_keywords": ["不可切除", "局部晚期", "肝转移", "多发转移", "转移瘤"],
        },
    ]

    for rule in risk_checks:
        op_hit = _contains_any(opinion_text, rule["opinion_keywords"])
        desc_hit = _contains_any(description_text, rule["description_keywords"])
        if rule["label"] == "淋巴结转移":
            desc_hit = _has_positive_ln(description_text)
        elif rule["label"] == "肾上腺受累/侵犯":
            desc_hit = _has_positive_adrenal_invasion(description_text)
        elif rule["label"] == "腹水/积液":
            desc_hit = _has_positive_ascites(description_text)
        if op_hit and not desc_hit:
            warnings.append(f"诊断意见包含“{rule['label']}”相关表述，但影像描述中缺少明确支撑。")

    if _contains_any(opinion_text, ["侵犯", "浸润"]) and not _contains_any(description_text, ["侵犯", "浸润", "累及"]):
        if _contains_any(description_text, ["粘连", "关系密切", "相邻"]):
            warnings.append("影像描述仅提示“粘连/关系密切/相邻”，但诊断意见出现了“侵犯/浸润”，建议人工复核。")

    return warnings


def fallback_rule_based_opinion(description_text: str) -> str:
    """
    当暂时没有接模型时的兜底版本。
    用于工程联调，但要避免把“未见明确胰腺占位”误判成“占位性病变”。
    """
    desc = normalize_text(description_text)
    parts = []

    negative_mass_phrases = [
        "未见明确胰腺占位",
        "未见明显胰腺占位",
        "未见明确占位",
        "未见明显占位",
        "未见胰腺占位",
        "胰腺未见明确占位",
        "胰腺未见明显占位",
    ]

    # 先做硬拦截：只要明确写了“未见占位”，就绝不能再往肿瘤/PDAC方向报
    if any(p in desc for p in negative_mass_phrases):
        return "未见明确胰腺占位。请结合临床及其它检查，随访。"

    if "胰体尾" in desc:
        loc = "胰体尾部"
    elif "胰头" in desc:
        loc = "胰头部"
    elif "胰颈" in desc:
        loc = "胰颈部"
    elif "胰体" in desc:
        loc = "胰体部"
    elif "胰尾" in desc:
        loc = "胰尾部"
    else:
        loc = "胰腺"

    low_density = _contains_any(desc, ["低密度", "密度：低", "密度低"])
    pdac_like_enhancement = _contains_any(
        desc,
        [
            "轻度延迟渐进性强化",
            "延迟渐进性强化",
            "不均匀渐进性强化",
            "低强化",
            "乏血供"
        ]
    )

    # 只有明确存在占位/病灶/肿块时，才允许输出肿瘤相关判断
    has_mass = _contains_any(desc, ["占位", "病灶", "肿块"])

    if low_density and pdac_like_enhancement and has_mass:
        parts.append(f"{loc}占位性病变，首先考虑胰腺导管腺癌")
    elif has_mass and _contains_any(desc, ["低密度", "密度：低", "密度低"]):
        parts.append(f"{loc}占位性病变，倾向恶性")
    elif has_mass:
        parts.append(f"{loc}占位性病变，性质待定")
    else:
        parts.append("未见明确胰腺占位")

    positive_markers = ["接触", "狭窄", "包绕", "受累", "累及", "侵犯", "管腔狭窄"]

    def vessel_positive(vessel_aliases):
        segments = []
        for line in desc.splitlines():
            line = line.strip()
            if not line:
                continue
            sub_parts = [x.strip() for x in line.replace("。", "；").split("；") if x.strip()]
            segments.extend(sub_parts)

        for alias in vessel_aliases:
            for seg in segments:
                if "可疑接触" in seg:
                    continue
                if alias in seg and any(m in seg for m in positive_markers) and "（－）" not in seg:
                    return True
        return False

    sa = vessel_positive(["脾动脉"])
    sv = vessel_positive(["脾静脉"])
    sma = vessel_positive(["SMA", "肠系膜上动脉"])
    ca = vessel_positive(["腹腔干", "CA"])
    cha = vessel_positive(["CHA", "肝总动脉"])
    pv = vessel_positive(["PV", "门静脉"])
    smv = vessel_positive(["SMV", "肠系膜上静脉"])

    vessel_parts = []

    if sa and sv:
        vessel_parts.append("脾血管受累")
    else:
        if sa:
            vessel_parts.append("脾动脉受累")
        if sv:
            vessel_parts.append("脾静脉受累")

    if sma:
        vessel_parts.append("肠系膜上动脉受累")
    if ca:
        vessel_parts.append("腹腔干受累")
    if cha:
        vessel_parts.append("肝总动脉受累")
    if pv:
        vessel_parts.append("门静脉受累")
    if smv:
        vessel_parts.append("肠系膜上静脉受累")

    if vessel_parts and has_mass:
        parts.append("并" + "、".join(vessel_parts))

    extra = []

    if _contains_any(desc, ["肝转移", "肝内多发结节", "肝内多发低密度灶"]):
        extra.append("肝转移可能")
    if _has_positive_ascites(desc):
        extra.append("腹水")
    if _contains_any(desc, ["腹膜", "网膜", "种植"]):
        extra.append("腹膜/网膜种植可能")
    if _has_positive_ln(desc):
        extra.append("淋巴结转移可能")

    text = "，".join([p for p in parts if p])

    if extra:
        text += "；" + "；".join(extra)

    if not text.endswith("。"):
        text += "。"

    if "请结合临床及其它检查" not in text:
        text += "请结合临床及其它检查，随访。"

    return text


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 300,
) -> str:
    """
    Windows 下也可直接用。
    适用于 OpenAI-compatible 接口：
    - vLLM
    - LM Studio
    - Ollama 的兼容接口
    - 其他兼容 OpenAI 的服务

    环境变量：
    - LLM_BASE_URL
    - LLM_API_KEY
    - LLM_MODEL
    """
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "EMPTY").strip()
    model = model_name or os.getenv("LLM_MODEL", "").strip()

    if not base_url:
        raise ValueError("缺少环境变量 LLM_BASE_URL")
    if not model:
        raise ValueError("缺少环境变量 LLM_MODEL")

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
    )

    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    message = resp.choices[0].message
    text = message.content
    if text is None or not str(text).strip():
        dumped = message.model_dump()
        text = dumped.get("reasoning_content") or (dumped.get("provider_specific_fields") or {}).get("reasoning") or ""
    if text is None:
        return ""
    return str(text).strip()




def enforce_extra_pancreatic_findings(description_text: str, opinion_text: str) -> str:
    desc = normalize_text(description_text)
    opinion = normalize_text(opinion_text)

    # 只强制保留相对明确的胰外发现；
    # 不再强制补“可疑淋巴结”，避免上游 LLM 假阳性进入诊断意见。
    required_items = [
        "肝内多发转移瘤",
        "腹腔少量积液",
    ]

    missing = []
    for item in required_items:
        if item in desc and item not in opinion:
            missing.append(item)

    if not missing:
        return opinion

    tail = "请结合临床及其它检查，随访。"
    opinion = opinion.replace(tail, "").strip()
    opinion = opinion.rstrip("。；， ")

    if opinion:
        opinion = opinion + "；" + "；".join(missing) + "。"
    else:
        opinion = "；".join(missing) + "。"

    if tail not in opinion:
        opinion += tail

    return opinion
def generate_diagnosis_opinion(
    description_text: str,
    guideline_items: Optional[List[Dict]] = None,
    example_items: Optional[List[Dict]] = None,
    use_llm: bool = False,
    model_name: Optional[str] = None,
    extra_pancreatic_predictions: Optional[Dict] = None,
) -> Dict:
    description_text = normalize_text(description_text)
    guideline_items = guideline_items or []
    example_items = example_items or []

    guideline_context = build_context_from_guidelines(guideline_items)
    example_context = build_context_from_examples(example_items)
    extra_pancreatic_context = build_extra_pancreatic_context(extra_pancreatic_predictions)

    user_prompt = build_user_prompt(
        description_text=description_text,
        guideline_context=guideline_context,
        example_context=example_context,
        extra_pancreatic_context=extra_pancreatic_context,
    )

    if use_llm:
        try:
            raw_output = call_llm(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model_name=model_name,
                temperature=0.2,
                max_tokens=800,
            )
            opinion_text = postprocess_opinion(raw_output)
            if not opinion_text:
                opinion_text = fallback_rule_based_opinion(description_text)
            opinion_text = enforce_extra_pancreatic_findings(description_text, opinion_text)
            llm_error = ""
        except Exception as e:
            opinion_text = fallback_rule_based_opinion(description_text)
            opinion_text = enforce_extra_pancreatic_findings(description_text, opinion_text)
            llm_error = str(e)
    else:
        opinion_text = fallback_rule_based_opinion(description_text)
        opinion_text = enforce_extra_pancreatic_findings(description_text, opinion_text)
        llm_error = ""

    warnings = validate_opinion_against_description(
        description_text=description_text,
        opinion_text=opinion_text,
    )

    return {
        "opinion_text": opinion_text,
        "warnings": warnings,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "guideline_context": guideline_context,
        "example_context": example_context,
        "extra_pancreatic_context": extra_pancreatic_context,
        "llm_error": llm_error,
    }


if __name__ == "__main__":
    demo_description = """
    1. 病灶
    病灶：实性；密度：低；大小：2.8*2.5cm；边界欠清；部位：胰尾。病灶增强扫描呈低强化，不均匀渐进性强化。
    2. 动脉
    SMA：（－）；腹腔干：（－）；CHA：（－）；脾动脉：与病灶接触，管腔未见明确狭窄。
    3. 静脉
    PV：（－）；SMV：（－）；脾静脉：与病灶接触，管腔轻度狭窄；门静脉-肠系膜上静脉汇合处：（－）。
    4. 邻近器官
    十二指肠未见明显异常；邻近胃；肝脏未见明显异常；脾脏未见明显异常；胆囊未见明显异常。
    """

    demo_guidelines = [
        {
            "id": "g1",
            "topic": "PDAC影像倾向",
            "text": "胰腺实性低密度占位伴轻度延迟渐进性强化或乏血供表现时，影像学首先考虑胰腺导管腺癌。"
        },
        {
            "id": "g2",
            "topic": "胰尾部脾血管受累归纳",
            "text": "胰尾部病灶若同时累及脾动脉及脾静脉，诊断意见中可归纳为脾血管受累。"
        }
    ]

    demo_examples = [
        {
            "id": "r1",
            "text": "胰尾部恶性占位，结合强化特征首先考虑胰腺导管腺癌，伴脾血管受累。"
        }
    ]

    result = generate_diagnosis_opinion(
        description_text=demo_description,
        guideline_items=demo_guidelines,
        example_items=demo_examples,
        use_llm=False,
    )

    print("===== 诊断意见 =====")
    print(result["opinion_text"])
    print("\n===== Warnings =====")
    print(result["warnings"])
    print("\n===== llm_error =====")
    print(result["llm_error"])
