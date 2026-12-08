def _safe_str(x):
    if x is None:
        return ""
    return str(x)


def _has_any_keyword(text, keywords):
    text = _safe_str(text)
    return any(k in text for k in keywords)


def _split_segments(text):
    text = _safe_str(text)
    parts = []
    for seg in text.replace("。", "；").replace(";", "；").split("；"):
        seg = seg.strip()
        if seg:
            parts.append(seg)
    return parts


def _is_negative_segment(seg):
    return any(w in seg for w in ["未见", "无明显", "未显示", "未发现", "不支持"])


def _has_positive_ln(text):
    for seg in _split_segments(text):
        if _is_negative_segment(seg):
            continue
        if any(k in seg for k in ["肿大淋巴结", "淋巴结转移", "转移性淋巴结"]):
            return True
        if "淋巴结" in seg and any(k in seg for k in ["短径", "长径", "增大", "肿大", "多发", "融合"]):
            return True
    return False


def _has_positive_adrenal_invasion(text):
    for seg in _split_segments(text):
        if "肾上腺" not in seg or _is_negative_segment(seg):
            continue
        if any(k in seg for k in ["受累", "侵犯", "累及", "受侵", "浸润", "分界不清", "粘连"]):
            return True
    return False


def extract_impression_inputs(structured_report):
    lesion = structured_report.get("lesion", {})
    artery = structured_report.get("artery", {})
    vein = structured_report.get("vein", {})
    adjacent = structured_report.get("adjacent_organs", {})
    other = structured_report.get("other_findings", {})

    remarks = other.get("remarks", [])
    remarks_text = " ".join([_safe_str(x) for x in remarks])

    info = {
        "case_id": structured_report.get("case_info", {}).get("case_id"),

        "lesion_present": lesion.get("present", False),
        "location_text": lesion.get("location_text"),
        "density": lesion.get("density"),
        "boundary": lesion.get("boundary"),
        "enhancement_pattern": lesion.get("enhancement_pattern"),
        "long_diameter_cm": lesion.get("long_diameter_cm"),
        "short_diameter_cm": lesion.get("short_diameter_cm"),

        "arterial_involvement": [],
        "venous_involvement": [],

        "adjacent_invasion": [],
        "liver_contact": adjacent.get("liver", {}).get("contact"),
        "spleen_contact": adjacent.get("spleen", {}).get("contact"),
        "stomach_contact": adjacent.get("stomach", {}).get("contact"),
        "duodenum_contact": adjacent.get("duodenum", {}).get("contact"),

        "lymph_nodes_text": other.get("lymph_nodes"),
        "liver_lesion_text": other.get("liver_lesion"),
        "kidney_lesion_text": other.get("kidney_lesion"),
        "adrenal_status_text": other.get("adrenal_status"),
        "bile_duct_status_text": other.get("bile_duct_status"),
        "remarks_text": remarks_text,

        "liver_metastasis": False,
        "lymph_node_metastasis": False,
        "ascites": False,
        "adrenal_invasion": False,
        "kidney_stone": False,
        "kidney_cyst": False,
    }

    # 动脉
    for vessel_name in ["SMA", "CA", "CHA", "SA"]:
        item = artery.get(vessel_name, {})
        relation = item.get("main_relation") or item.get("status")
        if relation and relation != "（－）":
            info["arterial_involvement"].append({
                "name": vessel_name,
                "relation": relation,
                "angle": item.get("contact_angle_deg"),
                "stenosis_grade": item.get("stenosis_grade"),
            })

    # 静脉
    for vessel_name in ["PV", "SMV", "SV", "Confluence"]:
        item = vein.get(vessel_name, {})
        relation = item.get("main_relation") or item.get("status")
        if relation and relation != "（－）":
            info["venous_involvement"].append({
                "name": vessel_name,
                "relation": relation,
                "angle": item.get("contact_angle_deg"),
                "stenosis_grade": item.get("stenosis_grade"),
            })

    # 邻近器官
    organ_map = {
        "duodenum": "十二指肠",
        "stomach": "胃",
        "liver": "肝脏",
        "spleen": "脾脏",
        "gallbladder": "胆囊",
    }
    for key, cn_name in organ_map.items():
        status = adjacent.get(key, {}).get("status")
        if status == "关系密切":
            info["adjacent_invasion"].append(cn_name)

    # 转移 / 晚期 / 其他
    big_text = " ".join([
        _safe_str(other.get("lymph_nodes")),
        _safe_str(other.get("liver_lesion")),
        _safe_str(other.get("kidney_lesion")),
        _safe_str(other.get("adrenal_status")),
        _safe_str(other.get("bile_duct_status")),
        remarks_text,
    ])

    if _has_any_keyword(big_text, ["肝转移", "肝内多发转移", "肝内转移", "转移瘤"]):
        info["liver_metastasis"] = True

    if _has_positive_ln(big_text):
        info["lymph_node_metastasis"] = True

    if _has_any_keyword(big_text, ["腹水", "腹腔积液", "少量积液"]):
        info["ascites"] = True

    if _has_positive_adrenal_invasion(big_text):
        info["adrenal_invasion"] = True

    if _has_any_keyword(big_text, ["肾结石"]):
        info["kidney_stone"] = True

    if _has_any_keyword(big_text, ["肾囊肿"]):
        info["kidney_cyst"] = True

    return info