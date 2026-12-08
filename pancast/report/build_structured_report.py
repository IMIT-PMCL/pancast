import re
from config.schema import get_empty_schema


DuctAbnormalStatus = {"中断", "狭窄", "扩张"}


def _relation_status(distance_mm, contact):
    if distance_mm is None or contact is None:
        return None
    if contact:
        return "关系密切"
    if distance_mm <= 3.0:
        return "邻近"
    return "未见明显异常"


def _clean_text(text):
    if not isinstance(text, str):
        return None
    text = text.strip().rstrip("。；; ")
    return text or None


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
    text = _clean_text(text)
    if not text:
        return True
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
    if text in exact_bad:
        return True
    if "淋巴结" in text and any(w in text for w in ["可疑", "疑似", "考虑", "可能"]):
        if not re.search(r"\d+(?:\.\d+)?\s*(?:cm|mm|厘米|毫米)", text, flags=re.IGNORECASE):
            return True
    if any(w in text for w in ["未见", "无明显", "无法判断", "不能判断", "未显示", "不支持"]):
        return True
    vague = any(w in text for w in ["可疑", "疑似", "考虑", "可能"])
    high_risk = any(w in text for w in ["肾上腺", "脾脏小结节", "脾小结节", "淋巴结", "腹膜后", "胰周"])
    if high_risk and not _has_specific_evidence(text):
        return True
    if vague and high_risk and not _has_specific_evidence(text):
        return True
    return False


def _sanitize_extra_items(items):
    if not isinstance(items, list):
        return []
    out = []
    for item in items:
        text = item
        if isinstance(item, dict):
            try:
                pred = int(item.get("pred", 0) or 0)
            except Exception:
                pred = 0
            if pred != 1:
                continue
            text = item.get("text") or item.get("label")
        text = _clean_text(text)
        if not text or _is_generic_suspicious_text(text):
            continue
        if text not in out:
            out.append(text)
    return out


def _copy_extra_label_prediction(src):
    src = src or {}
    try:
        pred = int(src.get("pred", 0) or 0)
    except Exception:
        pred = 0
    pred = 1 if pred == 1 else 0

    prob = src.get("prob")
    if prob is None:
        prob = src.get("confidence")
    threshold = src.get("threshold")

    custom_text = _clean_text(src.get("text"))
    if pred == 1 and (not custom_text or _is_generic_suspicious_text(custom_text)):
        pred = 0
        custom_text = None

    return {
        "prob": prob,
        "threshold": threshold,
        "pred": pred,
        "text": custom_text if pred == 1 else None,
    }


def _copy_duct_prediction(src, label):
    src = src or {}

    pred = src.get("pred", 0)
    try:
        pred = int(pred)
    except Exception:
        pred = 0
    pred = 1 if pred == 1 else 0

    prob = src.get("prob", None)
    threshold = src.get("threshold", None)

    status = _clean_text(src.get("status"))
    if status in ["正常", "未见明显异常", "无异常", "无"]:
        status = None
        if pred == 0:
            pred = 0

    upstream_dilation = src.get("upstream_dilation", None)
    if isinstance(upstream_dilation, str):
        t = upstream_dilation.strip().lower()
        if t in ["1", "true", "yes", "y", "有"]:
            upstream_dilation = True
        elif t in ["0", "false", "no", "n", "无", "否"]:
            upstream_dilation = False
        else:
            upstream_dilation = None
    elif isinstance(upstream_dilation, (int, float)):
        upstream_dilation = bool(int(upstream_dilation))
    elif not isinstance(upstream_dilation, bool):
        upstream_dilation = None

    text = _clean_text(src.get("text"))
    if text and label not in text:
        if text.startswith("："):
            text = f"{label}{text}"
        elif text.startswith(":"):
            text = f"{label}：{text[1:].strip()}"
        else:
            text = f"{label}：{text}"

    if pred == 1 and text is None and status in DuctAbnormalStatus:
        text = f"{label}：{status}"
        if status != "扩张" and upstream_dilation is True:
            text += "伴上游扩张"

    if pred == 0:
        status = None
        if upstream_dilation is not True:
            upstream_dilation = None
        text = None

    return {
        "prob": prob,
        "pred": pred,
        "threshold": threshold,
        "status": status,
        "upstream_dilation": upstream_dilation,
        "text": text,
    }


def build_structured_report(
    case_data,
    qc_result,
    lesion_features,
    location_features=None,
    density_features=None,
    boundary_features=None,
    relation_features=None,
    upstream_atrophy_features=None,
    vessel_features=None,
    stenosis_features=None,
    vessel_rule_features=None,
    arterial_variant_features=None,
    extra_pancreatic_predictions=None,
    ln_station_result=None,
):
    report = get_empty_schema()

    case_id = case_data["case_id"]

    report["case_info"]["case_id"] = case_id
    report["case_info"]["image_a_path"] = case_data["image_A"]["path"] if case_data["image_A"] is not None else None
    report["case_info"]["image_v_path"] = case_data["image_V"]["path"] if case_data["image_V"] is not None else None
    report["case_info"]["has_image_a"] = case_data["image_A"] is not None
    report["case_info"]["has_image_v"] = case_data["image_V"] is not None
    report["case_info"]["has_tumor_a"] = "tumor" in case_data["masks_A"]
    report["case_info"]["has_tumor_v"] = "tumor" in case_data["masks_V"]
    report["case_info"]["data_valid"] = qc_result["ok"]
    report["case_info"]["warnings"] = qc_result["warnings"] + qc_result["missing"]

    report["lesion"]["present"] = lesion_features["present"]
    report["lesion"]["lesion_type"] = "胰腺占位" if lesion_features["present"] else "未见明确占位"

    # QC safety gate: an empty tumor mask must NOT be silently reported as a confident
    # negative. Audited 2026-09-27: ~18% of production cases yield an empty tumor mask and
    # tumV detection recall is only ~94% on labelled data (Task013_tumorV). When no tumor
    # was segmented, flag the case for human review instead of asserting "未见明确占位".
    if not lesion_features["present"]:
        tumor_files_present = bool(
            report["case_info"]["has_tumor_a"] or report["case_info"]["has_tumor_v"]
        )
        reason_code = "tumor_mask_empty" if tumor_files_present else "tumor_mask_missing"
        report["case_info"]["review_required"] = True
        report["case_info"]["review_reason"] = (
            "肿瘤自动分割未生成掩膜（%s）；不能据此确认无占位，"
            "不除外病灶显示不满意或等/稍低密度病灶漏检，建议结合原始图像人工复核。" % reason_code
        )
        if "tumor_seg_no_mask" not in report["case_info"]["qc_flags"]:
            report["case_info"]["qc_flags"].append("tumor_seg_no_mask")
    else:
        report["case_info"]["review_required"] = False

    report["lesion"]["solid_cystic"] = lesion_features.get("solid_cystic") if lesion_features["present"] else None
    report["lesion"]["long_diameter_cm"] = lesion_features["long_diameter_cm"]
    report["lesion"]["short_diameter_cm"] = lesion_features["short_diameter_cm"]
    report["lesion"]["volume_ml"] = lesion_features["volume_ml"]
    report["lesion"]["image_phase_for_primary_measurement"] = "A"

    if location_features is not None:
        report["lesion"]["location_code"] = location_features.get("location_code")
        report["lesion"]["location_text"] = location_features.get("location_text")
        location_reasons = location_features.get("location_reason", [])
        if location_reasons:
            report["other_findings"]["remarks"].append("location_reason: " + "; ".join(location_reasons))
        base_code = location_features.get("base_location_code")
        base_text = location_features.get("base_location_text")
        if base_code is not None or base_text is not None:
            report["other_findings"]["remarks"].append(f"base_location: code={base_code}, text={base_text}")
        axis_range = location_features.get("tumor_axis_range_norm")
        if axis_range is not None:
            report["other_findings"]["remarks"].append(f"tumor_axis_range_norm: {axis_range}")

    if density_features is not None:
        report["lesion"]["density"] = density_features.get("density")
        report["lesion"]["enhancement_pattern"] = density_features.get("enhancement_pattern")
        unknown_reasons = density_features.get("unknown_reasons", []) or []
        if unknown_reasons:
            report["other_findings"]["remarks"].append(
                "enhancement_unknown_reason: " + "; ".join([str(x) for x in unknown_reasons])
            )

    if boundary_features is not None:
        report["lesion"]["boundary"] = boundary_features.get("boundary")

    if upstream_atrophy_features is not None:
        report["pancreas"]["upstream_parenchyma_atrophy"] = upstream_atrophy_features.get("upstream_parenchyma_atrophy")
        report["pancreas"]["upstream_atrophy_assessable"] = upstream_atrophy_features.get("assessable")
        report["pancreas"]["upstream_thickness_mm"] = upstream_atrophy_features.get("upstream_thickness_mm")
        report["pancreas"]["downstream_thickness_mm"] = upstream_atrophy_features.get("downstream_thickness_mm")
        report["pancreas"]["atrophy_ratio"] = upstream_atrophy_features.get("atrophy_ratio")
        report["pancreas"]["upstream_volume_per_cm_ml"] = upstream_atrophy_features.get("upstream_volume_per_cm_ml")
        report["pancreas"]["downstream_volume_per_cm_ml"] = upstream_atrophy_features.get("downstream_volume_per_cm_ml")

        atrophy_reasons = upstream_atrophy_features.get("reason", []) or []
        if atrophy_reasons:
            report["other_findings"]["remarks"].append(
                "upstream_atrophy_reason: " + "; ".join([str(x) for x in atrophy_reasons])
            )
        axis_range = upstream_atrophy_features.get("tumor_axis_range_norm")
        if axis_range is not None:
            report["other_findings"]["remarks"].append(
                f"upstream_atrophy_tumor_axis_range_norm: {axis_range}"
            )

    if relation_features is not None:
        for organ_name in ["duodenum", "stomach", "liver", "spleen", "gallbladder"]:
            item = relation_features.get(organ_name, {})
            d = item.get("distance_mm")
            c = item.get("contact")
            report["adjacent_organs"][organ_name]["distance_mm"] = d
            report["adjacent_organs"][organ_name]["contact"] = c
            report["adjacent_organs"][organ_name]["status"] = _relation_status(d, c)

    for vessel_name in ["SMA", "CA", "CHA", "SA"]:
        item = vessel_rule_features["artery"].get(vessel_name, {})
        report["artery"][vessel_name]["min_distance_mm"] = item.get("min_distance_mm")
        report["artery"][vessel_name]["contact"] = item.get("contact")
        report["artery"][vessel_name]["contact_ratio"] = item.get("contact_ratio")
        report["artery"][vessel_name]["contact_angle_deg"] = item.get("contact_angle_deg")
        report["artery"][vessel_name]["stenosis_grade"] = item.get("stenosis_grade")
        report["artery"][vessel_name]["status"] = item.get("main_relation")
        report["artery"][vessel_name]["main_relation"] = item.get("main_relation")
        report["artery"][vessel_name]["lumen_status"] = item.get("lumen_status")
        report["artery"][vessel_name]["encasement_extent"] = item.get("encasement_extent")

    for vessel_name in ["PV", "SMV", "SV", "Confluence"]:
        item = vessel_rule_features["vein"].get(vessel_name, {})
        report["vein"][vessel_name]["min_distance_mm"] = item.get("min_distance_mm")
        report["vein"][vessel_name]["contact"] = item.get("contact")
        report["vein"][vessel_name]["contact_ratio"] = item.get("contact_ratio")
        report["vein"][vessel_name]["contact_angle_deg"] = item.get("contact_angle_deg")
        report["vein"][vessel_name]["stenosis_grade"] = item.get("stenosis_grade")
        report["vein"][vessel_name]["status"] = item.get("main_relation")
        report["vein"][vessel_name]["main_relation"] = item.get("main_relation")
        report["vein"][vessel_name]["lumen_status"] = item.get("lumen_status")
        report["vein"][vessel_name]["encasement_extent"] = item.get("encasement_extent")

    if arterial_variant_features is not None:
        report["artery"]["arterial_variant"] = arterial_variant_features
        if arterial_variant_features.get("structured_text"):
            report["other_findings"]["remarks"].append(
                "arterial_variant: " + str(arterial_variant_features.get("structured_text"))
            )

    ep = report["other_findings"]["extra_pancreatic_predictions"]
    if extra_pancreatic_predictions is not None:
        ep["available"] = bool(extra_pancreatic_predictions.get("available", False))
        ep["method"] = extra_pancreatic_predictions.get("method")
        ep["model"] = extra_pancreatic_predictions.get("model")
        ep["ollama_base_url"] = extra_pancreatic_predictions.get("ollama_base_url")
        ep["extra_items"] = _sanitize_extra_items(extra_pancreatic_predictions.get("extra_items", []) or [])
        ep["rejected_extra_items"] = extra_pancreatic_predictions.get("rejected_extra_items", []) or []
        ep["mask_fallback"] = extra_pancreatic_predictions.get("mask_fallback", {}) or {}
        ep["quality_notes"] = extra_pancreatic_predictions.get("quality_notes", []) or []
        ep["montage_paths"] = extra_pancreatic_predictions.get("montage_paths", []) or []
        ep["mask_info"] = extra_pancreatic_predictions.get("mask_info", {}) or {}
        ep["raw_response"] = extra_pancreatic_predictions.get("raw_response")
        ep["llm_json"] = extra_pancreatic_predictions.get("llm_json", {}) or {}
        ep["error"] = extra_pancreatic_predictions.get("error", "") or ""

        for key in ["label_liver_mets", "label_ln", "label_ascites"]:
            copied = _copy_extra_label_prediction(extra_pancreatic_predictions.get(key, {}) or {})
            ep[key]["prob"] = copied.get("prob")
            ep[key]["threshold"] = copied.get("threshold")
            ep[key]["pred"] = copied.get("pred", 0)
            ep[key]["text"] = copied.get("text")

        pancreatic_duct = _copy_duct_prediction(
            extra_pancreatic_predictions.get("pancreatic_duct", {}) or {},
            label="胰管",
        )
        bile_duct = _copy_duct_prediction(
            extra_pancreatic_predictions.get("bile_duct", {}) or {},
            label="胆管",
        )
        ep["pancreatic_duct"] = pancreatic_duct
        ep["bile_duct"] = bile_duct

        report["pancreas"]["pancreatic_duct_status"] = pancreatic_duct.get("status")
        report["pancreas"]["pancreatic_duct_upstream_dilation"] = pancreatic_duct.get("upstream_dilation")
        report["pancreas"]["pancreatic_duct_text"] = pancreatic_duct.get("text")

        report["other_findings"]["bile_duct_status"] = bile_duct.get("status")
        report["other_findings"]["bile_duct_upstream_dilation"] = bile_duct.get("upstream_dilation")
        report["other_findings"]["bile_duct_text"] = bile_duct.get("text")

        if extra_pancreatic_predictions.get("error"):
            report["other_findings"]["remarks"].append(
                "extra_pancreatic_predict_error: " + str(extra_pancreatic_predictions.get("error"))
            )

    report["other_findings"]["ln_station_result"] = {
        "available": False,
        "stations": [],
        "candidate_count": 0,
        "error": "",
    }
    if ln_station_result is not None:
        report["other_findings"]["ln_station_result"] = ln_station_result
        if ln_station_result.get("stations"):
            report["other_findings"]["extra_pancreatic_predictions"]["label_ln"]["text"] = None
        if ln_station_result.get("error"):
            report["other_findings"]["remarks"].append(
                "ln_station_rule_error: " + str(ln_station_result.get("error"))
            )

    return report
