import re
def _fmt_size(long_cm, short_cm):
    if long_cm is None or short_cm is None:
        return None
    return f"{float(long_cm):.1f}*{float(short_cm):.1f}cm"


def _normalize_density_text(density_text):
    if density_text is None:
        return None
    mapping = {
        "低密度": "低",
        "等密度": "等",
        "高密度": "高",
    }
    return mapping.get(density_text, density_text)


def _has_specific_evidence(text):
    if not isinstance(text, str):
        return False
    if re.search(r"\d+(?:\.\d+)?\s*(?:cm|mm|厘米|毫米)", text, flags=re.IGNORECASE):
        return True
    return any(t in text for t in [
        "左", "右", "双侧", "多发", "大小", "直径", "短径", "长径",
        "增大", "肿大", "增粗", "低密度", "强化", "环形", "结石",
        "壁增厚", "积液", "腹水", "囊肿", "实性", "低强化",
    ])


def _is_generic_suspicious_text(text):
    if not isinstance(text, str):
        return True
    s = text.strip().rstrip("。；; ")
    exact_bad = {
        "肾上腺结节可疑",
        "脾脏小结节可疑",
        "脾小结节可疑",
        "胰周/腹膜后区域淋巴结可疑",
        "胰周/腹膜后淋巴结可疑",
        "腹腔可疑肿大淋巴结显示",
        "腹腔淋巴结可疑",
        "淋巴结可疑",
        "肝门/肝十二指肠韧带区见可疑肿大淋巴结",
        "腹腔干/肝总动脉周围见可疑肿大淋巴结",
        "SMA根部区见可疑肿大淋巴结",
        "腹主动脉旁见可疑肿大淋巴结",
    }
    if s in exact_bad:
        return True
    if "淋巴结" in s and any(w in s for w in ["可疑", "疑似", "考虑", "可能"]):
        if not re.search(r"\d+(?:\.\d+)?\s*(?:cm|mm|厘米|毫米)", s, flags=re.IGNORECASE):
            return True
    if any(w in s for w in ["未见", "无明显", "无法判断", "不能判断", "未显示", "不支持"]):
        return True
    vague = any(w in s for w in ["可疑", "疑似", "考虑", "可能"])
    high_risk = any(w in s for w in ["肾上腺", "脾脏小结节", "脾小结节", "淋巴结", "腹膜后", "胰周"])
    if high_risk and not _has_specific_evidence(s):
        return True
    if vague and high_risk and not _has_specific_evidence(s):
        return True
    return False


def _clean_extra_item(text):
    if text is None:
        return None
    text = str(text).strip().rstrip("。；; ")
    if not text or text in ["无", "未见", "未见明显异常", "未知"]:
        return None
    if text.startswith(("\u80f0\u7ba1", "\u80c6\u7ba1", "\u80c6\u9053")):
        return None
    if _is_generic_suspicious_text(text):
        return None
    return text


def _append_unique(items, text):
    text = _clean_extra_item(text)
    if not text:
        return
    for old in items:
        if text == old or text in old or old in text:
            return
    items.append(text)


def _adjacent_text(label, item):
    status = item.get("status")
    if status is None:
        return None
    if status == "未见明显异常":
        return f"{label}未见明显异常"
    if status == "邻近":
        return f"邻近{label}"
    if status == "关系密切":
        return f"与{label}关系密切"
    return f"{label}{status}"


def _build_single_vessel_sentence(label, item):
    main_relation = item.get("main_relation") or item.get("status")
    lumen_status = item.get("lumen_status")
    encasement_extent = item.get("encasement_extent")
    stenosis_grade = item.get("stenosis_grade")

    def _append_lumen(parts):
        if stenosis_grade == '轻度狭窄':
            parts.append('管腔轻度狭窄')
        elif stenosis_grade == '狭窄':
            parts.append('管腔狭窄')
        elif stenosis_grade == '闭塞':
            parts.append('管腔闭塞')
        elif lumen_status and lumen_status != '管腔未见明确狭窄':
            parts.append(lumen_status)
        return parts

    if main_relation is None:
        return f"{label}：未知"
    if main_relation == '（－）':
        return f"{label}：（－）"
    if main_relation == '可疑接触':
        main_relation = '接触'

    if main_relation == '接触':
        parts = ['与病灶接触']
        if encasement_extent:
            parts.append(encasement_extent)
        _append_lumen(parts)
        return f"{label}：" + '，'.join(parts)

    if main_relation == '侵犯':
        parts = ['局部侵犯']
        if encasement_extent:
            parts.append(encasement_extent)
        _append_lumen(parts)
        return f"{label}：" + '，'.join(parts)

    if main_relation == '狭窄':
        parts = ['与病灶接触']
        if encasement_extent:
            parts.append(encasement_extent)
        _append_lumen(parts)
        if len(parts) == 1:
            parts.append('狭窄')
        return f"{label}：" + '，'.join(parts)

    if main_relation == '闭塞':
        parts = ['与病灶接触']
        if encasement_extent:
            parts.append(encasement_extent)
        parts.append('管腔闭塞')
        return f"{label}：" + '，'.join(parts)

    if main_relation == '浸润':
        parts = ['局部浸润']
        if encasement_extent:
            parts.append(encasement_extent)
        _append_lumen(parts)
        return f"{label}：" + '，'.join(parts)

    if main_relation == '包绕':
        parts = ['与病灶包绕']
        if encasement_extent:
            parts.append(encasement_extent)
        _append_lumen(parts)
        return f"{label}：" + '，'.join(parts)

    return f"{label}：{main_relation}"

def _format_arterial_variant_sentence(arterial_variant):
    if not isinstance(arterial_variant, dict):
        return None
    text = str(arterial_variant.get("report_text") or "").strip()
    if not text:
        return None
    return text.rstrip("。；; ")


def _normalize_duct_report_text(label, text):
    if not isinstance(text, str):
        return None
    text = text.strip().rstrip("\u3002\uff1b; ")
    if not text:
        return None
    if label == "\u80c6\u7ba1":
        t = text.replace(" ", "")
        if t.startswith("\u80c6\u7ba1\uff1a"):
            t = t.split("\uff1a", 1)[1]
        if t.startswith("\u80c6\u7ba1:"):
            t = t.split(":", 1)[1]
        if "\u80c6\u9053\u6897\u963b" in t:
            return "\u6269\u5f20"
    return text


def _build_duct_sentence(label, duct_item=None, status=None, upstream_dilation=None, text=None):
    if isinstance(duct_item, dict):
        if status is None:
            status = duct_item.get("status")
        if upstream_dilation is None:
            upstream_dilation = duct_item.get("upstream_dilation")
        if text is None:
            text = duct_item.get("text")
        pred = duct_item.get("pred", None)
        if pred in [0, False] and not text and not status:
            return None

    if isinstance(text, str):
        text = _normalize_duct_report_text(label, text)
    else:
        text = None
    if text:
        if label not in text:
            if text.startswith("："):
                return f"{label}{text}"
            return f"{label}：{text}"
        return text

    if isinstance(status, str):
        status = status.strip().rstrip("。；; ")
    else:
        status = None
    if status in [None, "", "正常", "未见明显异常", "无异常", "无", "未知"]:
        return None

    sentence = f"{label}：{status}"
    if status != "扩张" and upstream_dilation is True:
        sentence += "伴上游扩张"
    return sentence


def build_text_report(structured_report):
    lesion = structured_report["lesion"]
    case_info = structured_report.get("case_info", {})
    pancreas = structured_report.get("pancreas", {})
    artery = structured_report["artery"]
    vein = structured_report["vein"]
    adjacent = structured_report["adjacent_organs"]
    gallbladder = structured_report["gallbladder"]
    other_findings = structured_report.get("other_findings", {})
    extra_pred = other_findings.get("extra_pancreatic_predictions", {})
    ln_station_result = other_findings.get("ln_station_result", {})

    lines = []

    pancreatic_duct_sentence = _build_duct_sentence(
        "胰管",
        duct_item=extra_pred.get("pancreatic_duct", {}),
        status=pancreas.get("pancreatic_duct_status"),
        upstream_dilation=pancreas.get("pancreatic_duct_upstream_dilation"),
        text=pancreas.get("pancreatic_duct_text"),
    )
    bile_duct_sentence = _build_duct_sentence(
        "胆管",
        duct_item=extra_pred.get("bile_duct", {}),
        status=other_findings.get("bile_duct_status"),
        upstream_dilation=other_findings.get("bile_duct_upstream_dilation"),
        text=other_findings.get("bile_duct_text"),
    )
    lesion_duct_sentences = [x for x in [pancreatic_duct_sentence] if x]
    extra_duct_sentences = [x for x in [bile_duct_sentence] if x]

    if lesion.get("present"):
        lesion_parts = []
        if lesion.get("solid_cystic") is not None:
            lesion_parts.append(f"{lesion['solid_cystic']}")
        density_text = _normalize_density_text(lesion.get("density"))
        if density_text is not None:
            lesion_parts.append(f"密度：{density_text}")
        size_text = _fmt_size(lesion.get("long_diameter_cm"), lesion.get("short_diameter_cm"))
        if size_text is not None:
            lesion_parts.append(f"大小：{size_text}")
        if lesion.get("boundary") not in [None, "未知"]:
            lesion_parts.append(f"边界{lesion['boundary']}")
        if lesion.get("location_text") not in [None, "未知"]:
            lesion_parts.append(f"部位：{lesion['location_text']}")

        line1 = "1. 病灶\n"
        line1 += "病灶：" + "；".join(lesion_parts) + "。"
        if lesion.get("enhancement_pattern") not in [None, "未知"]:
            line1 += f"病灶增强扫描呈{lesion['enhancement_pattern']}。"
        if pancreas.get("upstream_parenchyma_atrophy") == "有":
            line1 += "上游胰腺实质萎缩。"
        for duct_text in lesion_duct_sentences:
            line1 += duct_text + "。"
        lines.append(line1)
    else:
        # QC safety gate: when the tumor mask is empty, do NOT emit a bare confident
        # negative — carry the human-review caveat (see build_structured_report).
        if case_info.get("review_required"):
            review_note = case_info.get("review_reason") or (
                "肿瘤自动分割未生成掩膜，不能据此确认无占位，建议结合原始图像人工复核。"
            )
            line1 = "1. 病灶\n未见明确胰腺占位。【待人工复核】" + review_note
        else:
            line1 = "1. 病灶\n未见明确胰腺占位。"
        for duct_text in lesion_duct_sentences:
            line1 += duct_text + "。"
        lines.append(line1)

    artery_items = [
        _build_single_vessel_sentence("SMA", artery["SMA"]),
        _build_single_vessel_sentence("腹腔干", artery["CA"]),
        _build_single_vessel_sentence("CHA", artery["CHA"]),
        _build_single_vessel_sentence("脾动脉", artery["SA"]),
    ]
    variant_sentence = _format_arterial_variant_sentence(artery.get("arterial_variant"))
    if variant_sentence:
        artery_items.append(variant_sentence)
    lines.append("2. 动脉\n" + "；".join(artery_items) + "。")

    lines.append("3. 静脉\n" + "；".join([
        _build_single_vessel_sentence("PV", vein["PV"]),
        _build_single_vessel_sentence("SMV", vein["SMV"]),
        _build_single_vessel_sentence("脾静脉", vein["SV"]),
        _build_single_vessel_sentence("门静脉-肠系膜上静脉汇合处", vein["Confluence"]),
    ]) + "。")

    extra_items = []
    for duct_text in extra_duct_sentences:
        _append_unique(extra_items, duct_text)
    for cn_name, key in [("十二指肠", "duodenum"), ("胃", "stomach"), ("肝脏", "liver"), ("脾脏", "spleen"), ("胆囊", "gallbladder")]:
        txt = _adjacent_text(cn_name, adjacent[key])
        if txt is not None and txt != f"{cn_name}未见明显异常":
            _append_unique(extra_items, txt)

    if gallbladder.get("status_text") not in [None, "未知"] and gallbladder["status_text"] == "增大":
        _append_unique(extra_items, "胆囊增大")

    for key in ["label_liver_mets", "label_ascites"]:
        _append_unique(extra_items, extra_pred.get(key, {}).get("text"))
    for text in extra_pred.get("extra_items", []) or []:
        _append_unique(extra_items, text)

    station_items = ln_station_result.get("stations", []) if isinstance(ln_station_result, dict) else []
    if station_items:
        for item in station_items:
            _append_unique(extra_items, item.get("text"))
    else:
        _append_unique(extra_items, extra_pred.get("label_ln", {}).get("text"))

    if extra_items:
        lines.append("4. 胰外情况\n" + "。".join(extra_items) + "。")
    else:
        lines.append("4. 胰外情况\n未见明显异常。")
    return "\n".join(lines)
