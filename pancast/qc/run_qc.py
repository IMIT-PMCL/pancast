#!/usr/bin/env python3
"""Evidence-grounded post-drafting verification (QC) agent for generated PDAC CT reports.

Rule-based and side-effect light: reads existing structured JSON + text reports and writes
separate QC artifacts. Checkers: vessels, PV/SMV confluence consistency, arterial variants,
ducts, extrapancreatic findings, lesion, description-impression consistency, and upstream
reliability (image quality / phase / segmentation source attribution). An optional LLM semantic
check (--enable_llm) uses an on-premises OpenAI-compatible endpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


SEVERITY_RANK = {"pass": 0, "minor": 1, "major": 2, "critical": 3}
VESSEL_CN = {
    "SMA": "肠系膜上动脉",
    "CA": "腹腔干",
    "CHA": "肝总动脉",
    "SA": "脾动脉",
    "PV": "门静脉",
    "SMV": "肠系膜上静脉",
    "SV": "脾静脉",
    "Confluence": "门静脉-肠系膜上静脉汇合处",
}


@dataclass
class QCFlag:
    flag_id: str
    module: str
    error_type: str
    severity: str
    section: str
    current_text: str
    evidence: dict[str, Any]
    evidence_level: str
    reason: str
    suggestion: str
    suspected_error_source: str = "report_generation"
    source_confidence: str = "medium"
    fix_policy: str = "suggestion_only"
    recommended_action: str = "manual_review"


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def split_report_sections(text: str) -> dict[str, str]:
    description = text
    impression = ""
    m = re.search(r"放射学诊断\s*(.*)", text, flags=re.S)
    if m:
        impression = m.group(1).strip()
        description = text[: m.start()].strip()
    m2 = re.search(r"放射学表现\s*(.*)", description, flags=re.S)
    if m2:
        description = m2.group(1).strip()
    return {"description": description, "diagnostic_opinion": impression}


def norm_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def is_positive_value(value: Any) -> bool:
    if value is True:
        return True
    if value in (False, None):
        return False
    s = str(value)
    negative = ["（－）", "(-)", "阴性", "未见", "无", "negative", "0"]
    unknown = ["未知", "不详", "无法评估", "none", "null"]
    if any(x in s for x in negative):
        return False
    if any(x.lower() in s.lower() for x in unknown):
        return False
    return bool(s.strip())


def vessel_supported_level(v: dict[str, Any]) -> int:
    """0 none, 1 contact, 2 encasement, 3 stenosis, 4 occlusion."""
    text = "".join(str(v.get(k) or "") for k in ("status", "main_relation", "lumen_status", "encasement_extent", "stenosis_grade"))
    angle = v.get("contact_angle_deg")
    contact = bool(v.get("contact")) or is_positive_value(v.get("status"))
    if any(w in text for w in ["闭塞", "中断"]):
        return 4
    if any(w in text for w in ["狭窄", "受压变窄"]):
        return 3
    try:
        if angle is not None and float(angle) >= 180:
            return 2
    except (TypeError, ValueError):
        pass
    if any(w in text for w in ["包绕", "侵犯"]):
        return 2
    if contact or any(w in text for w in ["接触", "贴邻", "关系密切", "邻近"]):
        return 1
    return 0


def text_mentions_vessel_problem(text: str, vessel_key: str) -> int:
    """Return the strongest vessel involvement level stated in nearby text."""
    raw = text or ""
    t = norm_text(raw)
    names = [vessel_key, VESSEL_CN.get(vessel_key, vessel_key)]
    strongest = 0

    # Chinese reports often list vessels as semicolon-separated items. Checking
    # the whole paragraph makes nearby pancreatic duct "中断" look like vessel
    # occlusion, so keep matching local to the vessel item.
    segments = re.split(r"[；;\n。]", raw)
    matched_segments = []
    for seg in segments:
        compact = norm_text(seg)
        if any(n and n in compact for n in names):
            matched_segments.append(compact)
    if not matched_segments:
        return 0

    def negated(seg: str, word: str) -> bool:
        idx = seg.find(word)
        if idx < 0:
            return False
        prefix = seg[max(0, idx - 8) : idx]
        return any(n in prefix for n in ["未见", "未发现", "无", "不伴", "未明确"])

    for window in matched_segments:
        if any(w in window and not negated(window, w) for w in ["闭塞", "中断"]):
            strongest = max(strongest, 4)
        if any(w in window and not negated(window, w) for w in ["狭窄", "受压变窄"]):
            strongest = max(strongest, 3)
        if any(w in window for w in ["包绕", "侵犯", "侵及"]):
            strongest = max(strongest, 2)
        if any(w in window for w in ["接触", "贴邻", "关系密切", "邻近"]):
            strongest = max(strongest, 1)
    return strongest


def check_vessels(structured: dict[str, Any], sections: dict[str, str], flags: list[QCFlag]) -> None:
    report_text = sections["description"] + "\n" + sections["diagnostic_opinion"]
    for group_name in ("artery", "vein"):
        for vessel, info in (structured.get(group_name) or {}).items():
            if not isinstance(info, dict) or vessel == "arterial_variant":
                continue
            supported = vessel_supported_level(info)
            stated = text_mentions_vessel_problem(report_text, vessel)
            if stated > supported and stated >= 2:
                flags.append(
                    QCFlag(
                        flag_id="",
                        module="vascular_checker",
                        error_type="vascular_overstatement",
                        severity="major" if stated < 4 else "critical",
                        section="全报告",
                        current_text=VESSEL_CN.get(vessel, vessel),
                        evidence={"vessel": vessel, **info, "supported_level": supported, "text_level": stated},
                        evidence_level="hard_structured",
                        reason="报告中的血管受累程度重于结构化证据支持的程度。",
                        suggestion=f"建议核对{VESSEL_CN.get(vessel, vessel)}描述，避免将接触/邻近写成侵犯、狭窄或闭塞。",
                    )
                )
            if supported >= 1 and vessel not in norm_text(report_text) and VESSEL_CN.get(vessel, "") not in report_text:
                flags.append(
                    QCFlag(
                        flag_id="",
                        module="vascular_checker",
                        error_type="major_omission",
                        severity="major",
                        section="影像描述",
                        current_text="",
                        evidence={"vessel": vessel, **info, "supported_level": supported},
                        evidence_level="hard_structured",
                        reason="结构化结果提示血管关系阳性，但报告中未明确提及对应血管。",
                        suggestion=f"建议补充{VESSEL_CN.get(vessel, vessel)}与病灶关系。",
                    )
                )



def check_pv_smv_confluence_consistency(structured: dict[str, Any], flags: list[QCFlag]) -> None:
    vein = structured.get("vein") or {}
    confluence = vein.get("Confluence") or vein.get("confluence") or vein.get("PV_SMV_confluence") or {}
    if not isinstance(confluence, dict):
        return
    confluence_level = vessel_supported_level(confluence)
    if confluence_level < 2:
        return

    def is_explicit_negative_vessel(item: Any) -> bool:
        if not isinstance(item, dict):
            return False
        blob = "".join(str(item.get(k) or "") for k in ("status", "main_relation", "lumen_status", "encasement_extent", "stenosis_grade"))
        negative_tokens = ["(-)", "\uff08-\uff09", "\uff08\uff0d\uff09", "\u9634\u6027", "\u672a\u89c1", "\u65e0", "negative"]
        positive_tokens = ["\u63a5\u89e6", "\u53ef\u7591", "\u5305\u7ed5", "\u4fb5\u72af", "\u7d2f\u53ca", "\u72ed\u7a84", "\u95ed\u585e", "\u53d7\u538b", ">180", "\uff1e180", "<180", "\uff1c180"]
        return any(x in blob for x in negative_tokens) and not any(x in blob for x in positive_tokens) and item.get("contact") is not True

    inconsistent = []
    for vessel in ["PV", "SMV"]:
        item = vein.get(vessel) or {}
        if is_explicit_negative_vessel(item):
            inconsistent.append(vessel)
    if not inconsistent:
        return

    confluence_text = "".join(str(confluence.get(k) or "") for k in ("status", "main_relation", "lumen_status", "encasement_extent", "stenosis_grade"))
    current = "门静脉-肠系膜上静脉汇合处阳性，但" + "、".join(VESSEL_CN.get(v, v) for v in inconsistent) + "为阴性"
    flags.append(
        QCFlag(
            flag_id="",
            module="vascular_checker",
            error_type="vascular_segment_consistency_warning",
            severity="major",
            section="影像描述",
            current_text=current,
            evidence={
                "confluence": confluence,
                "confluence_supported_level": confluence_level,
                "negative_parent_segments": inconsistent,
                "confluence_text": confluence_text,
            },
            evidence_level="hard_structured",
            reason="门静脉-肠系膜上静脉汇合处已提示包绕/侵犯/狭窄/闭塞，但相邻PV或SMV字段为阴性，血管分段描述存在不一致风险。",
            suggestion="建议复核PV、SMV及汇合处的血管分割、接触角和管腔状态；若病变仅累及汇合处，应在报告中明确限定为汇合处受累，避免PV/SMV阴性与汇合处重度受累并列造成歧义。",
            suspected_error_source="vascular_feature_or_report_consistency_issue",
            source_confidence="high",
        )
    )


def check_arterial_variant(structured: dict[str, Any], sections: dict[str, str], flags: list[QCFlag]) -> None:
    artery = structured.get("artery") or {}
    variant = artery.get("arterial_variant")
    if not isinstance(variant, dict):
        return
    report_text = sections["description"] + "\n" + sections["diagnostic_opinion"]
    variant_text = " ".join(
        str(x or "")
        for x in [
            variant.get("report_text"),
            variant.get("structured_text"),
            report_text,
        ]
    )
    variants = variant.get("variants") or []
    if not isinstance(variants, list):
        variants = []

    uncommon_patterns = [
        "?????????",
        "??????????",
        "?????????",
        "?????????",
        "?????????",
    ]
    suspicious_items: list[dict[str, Any]] = []
    for item in variants:
        if not isinstance(item, dict):
            continue
        vessel = str(item.get("vessel") or "")
        vessel_cn = str(item.get("vessel_cn") or vessel)
        origin = str(item.get("origin") or "")
        origin_cn = str(item.get("origin_cn") or origin)
        confidence = str(item.get("confidence") or "")
        status = str(item.get("status") or "")
        text = str(item.get("text") or "")
        reason = str(item.get("reason") or "")
        is_uncommon_origin = origin in {"SA"} or origin_cn == "???" or any(p in text for p in uncommon_patterns)
        is_low_confidence = confidence in {"low", "unknown", "medium"} or status == "??" or not origin
        if is_uncommon_origin or is_low_confidence:
            suspicious_items.append(
                {
                    "vessel": vessel,
                    "vessel_cn": vessel_cn,
                    "origin": origin,
                    "origin_cn": origin_cn,
                    "confidence": confidence,
                    "status": status,
                    "text": text,
                    "reason": reason,
                    "uncommon_origin": is_uncommon_origin,
                    "low_confidence_or_suspected": is_low_confidence,
                }
            )

    if any(p in variant_text for p in uncommon_patterns):
        suspicious_items.append({"text": "????????????", "matched_patterns": [p for p in uncommon_patterns if p in variant_text], "uncommon_origin": True})

    if variant.get("variant_status") in {"?", "??"} and not variant.get("assessable_complete", True):
        suspicious_items.append(
            {
                "variant_status": variant.get("variant_status"),
                "assessable_complete": variant.get("assessable_complete"),
                "structured_text": variant.get("structured_text"),
                "low_confidence_or_suspected": True,
            }
        )

    if not suspicious_items:
        return
    flags.append(
        QCFlag(
            flag_id="",
            module="arterial_variant_checker",
            error_type="arterial_variant_reliability_warning",
            severity="major" if any(x.get("uncommon_origin") for x in suspicious_items if isinstance(x, dict)) else "minor",
            section="\u52a8\u8109\u53d8\u5f02",
            current_text=str(variant.get("report_text") or variant.get("structured_text") or "????"),
            evidence={"arterial_variant": variant, "suspicious_items": suspicious_items},
            evidence_level="hard_structured",
            reason="\u62a5\u544a\u6216\u7ed3\u6784\u5316\u7ed3\u679c\u63d0\u793a\u5c11\u89c1/\u4f4e\u7f6e\u4fe1\u5ea6\u52a8\u8109\u53d8\u5f02\uff0c\u5b58\u5728\u8840\u7ba1\u53d8\u5f02\u8bc6\u522b\u9519\u8bef\u98ce\u9669\u3002",
            suggestion="\u5efa\u8bae\u4eba\u5de5\u590d\u6838\u52a8\u8109\u5206\u5272\u3001\u8840\u7ba1\u8ffd\u8e2a\u53ca\u539f\u59cbCTA/MPR\u56fe\u50cf\uff1b\u5c24\u5176\u907f\u514d\u5728\u672a\u786e\u8ba4\u65f6\u5199\u6210\u5c11\u89c1\u53d8\u5f02\uff0c\u5982\u809d\u603b\u52a8\u8109\u8d77\u81ea\u813e\u52a8\u8109\u3002",
            suspected_error_source="vascular_variant_extraction_issue",
            source_confidence="medium",
            fix_policy="suggestion_only",
            recommended_action="manual_review",
        )
    )

def check_ducts(structured: dict[str, Any], sections: dict[str, str], flags: list[QCFlag]) -> None:
    pancreas = structured.get("pancreas") or {}
    other = structured.get("other_findings") or {}
    text = sections["description"]
    pairs = [
        ("pancreatic_duct_upstream_dilation", pancreas.get("pancreatic_duct_upstream_dilation"), "胰管", "pancreatic_duct"),
        ("bile_duct_upstream_dilation", other.get("bile_duct_upstream_dilation"), "胆管", "bile_duct"),
    ]
    preds = (other.get("extra_pancreatic_predictions") or {})
    if isinstance(preds.get("pancreatic_duct"), dict) and pairs[0][1] is None:
        pairs[0] = (pairs[0][0], preds["pancreatic_duct"].get("upstream_dilation") or preds["pancreatic_duct"].get("status"), pairs[0][2], pairs[0][3])
    if isinstance(preds.get("bile_duct"), dict) and pairs[1][1] is None:
        pairs[1] = (pairs[1][0], preds["bile_duct"].get("upstream_dilation") or preds["bile_duct"].get("status"), pairs[1][2], pairs[1][3])
    for field, value, cn, module_suffix in pairs:
        mentioned_dilation = cn in text and any(w in text for w in ["扩张", "增宽", "梗阻"])
        if is_positive_value(value) and not mentioned_dilation:
            flags.append(
                QCFlag(
                    flag_id="",
                    module="duct_checker",
                    error_type="major_omission",
                    severity="major",
                    section="影像描述",
                    current_text="",
                    evidence={field: value},
                    evidence_level="hard_structured",
                    reason=f"结构化结果提示{cn}扩张/异常，但报告正文未明确描述。",
                    suggestion=f"建议补充{cn}是否扩张及其程度。",
                )
            )


def check_extrapancreatic(structured: dict[str, Any], sections: dict[str, str], flags: list[QCFlag]) -> None:
    other = structured.get("other_findings") or {}
    preds = other.get("extra_pancreatic_predictions") or {}
    impression = sections["diagnostic_opinion"]
    report_text = sections["description"] + "\n" + impression
    liver_pred = ((preds.get("label_liver_mets") or {}).get("pred") if isinstance(preds.get("label_liver_mets"), dict) else None)
    ln_pred = ((preds.get("label_ln") or {}).get("pred") if isinstance(preds.get("label_ln"), dict) else None)
    if liver_pred == 0 and "肝转移" in impression:
        flags.append(
            QCFlag(
                flag_id="",
                module="extrapancreatic_checker",
                error_type="model_evidence_mismatch",
                severity="major",
                section="放射学诊断",
                current_text="肝转移",
                evidence={"label_liver_mets.pred": liver_pred, "liver_lesion": other.get("liver_lesion")},
                evidence_level="model_assisted",
                reason="诊断意见写肝转移，但胰外模型预测未支持该结论；该证据为模型辅助结果，不能作为最终阴性真值。",
                suggestion="建议人工复核肝脏原图/原始报告；在复核前避免写成明确肝转移。",
            )
        )
    if ln_pred == 0 and "淋巴结转移" in impression:
        flags.append(
            QCFlag(
                flag_id="",
                module="extrapancreatic_checker",
                error_type="model_evidence_mismatch",
                severity="major",
                section="放射学诊断",
                current_text="淋巴结转移",
                evidence={"label_ln.pred": ln_pred, "lymph_nodes": other.get("lymph_nodes")},
                evidence_level="model_assisted",
                reason="诊断意见写淋巴结转移，但胰外模型预测未支持明确转移；该证据为模型辅助结果，需人工复核。",
                suggestion="建议人工复核淋巴结；在复核前避免将模型未支持的发现写成明确转移。",
            )
        )
    if any(w in report_text for w in ["可疑淋巴结转移", "淋巴结转移"]) and other.get("lymph_nodes") == "未知":
        flags.append(
            QCFlag(
                flag_id="",
                module="uncertainty_checker",
                error_type="uncertainty_escalation",
                severity="major",
                section="全报告",
                current_text="淋巴结转移",
                evidence={"lymph_nodes": other.get("lymph_nodes"), "label_ln.pred": ln_pred},
                evidence_level="model_assisted",
                reason="结构化证据不足以支持明确淋巴结转移。",
                suggestion="建议使用可疑/待排等不确定表述，或交由人工复核。",
            )
        )


def check_lesion(structured: dict[str, Any], sections: dict[str, str], flags: list[QCFlag]) -> None:
    lesion = structured.get("lesion") or {}
    description = sections["description"]

    def location_mentioned_or_compatible(code: str, text: str, report_text: str) -> tuple[bool, str]:
        if not text or text == "未知":
            return True, ""
        if text in report_text:
            return True, ""
        aliases = {
            "head": ["胰头", "胰头部", "钩突", "胰头钩突", "壶腹周围", "壶腹部", "十二指肠乳头区"],
            "head_body": ["胰头体", "胰头体部", "胰头", "胰体", "胰颈"],
            "body": ["胰体", "胰体部", "胰颈"],
            "body_tail": ["胰体尾", "胰体尾部", "胰体", "胰尾"],
            "tail": ["胰尾", "胰尾部"],
            "diffuse": ["弥漫", "全胰", "胰腺多发"],
        }
        for alias in aliases.get(code or "", []):
            if alias in report_text:
                return True, f"compatible_alias:{alias}"
        # Current structured output has no true neck/uncinate/ampullary class.
        # Treat these as granularity differences rather than hard location errors.
        fine_terms = ["胰颈", "钩突", "壶腹", "十二指肠乳头"]
        for term in fine_terms:
            if term in report_text and code in {"head", "head_body", "body"}:
                return True, f"fine_location_not_modeled:{term}"
        return False, ""

    loc_code = lesion.get("location_code")
    loc_text = lesion.get("location_text")
    ok, loc_reason = location_mentioned_or_compatible(loc_code, loc_text, description)
    if lesion.get("present") and loc_text and not ok:
        flags.append(
            QCFlag(
                flag_id="",
                module="lesion_checker",
                error_type="major_omission",
                severity="major",
                section="影像描述",
                current_text="",
                evidence={"location_text": lesion.get("location_text")},
                evidence_level="hard_structured",
                reason="结构化结果包含病灶部位，但影像描述未明确匹配该部位。",
                suggestion=f"建议核对并补充病灶部位：{lesion.get('location_text')}。",
            )
        )
    elif loc_reason:
        flags.append(
            QCFlag(
                flag_id="",
                module="lesion_checker",
                error_type="location_granularity_note",
                severity="minor",
                section="影像描述",
                current_text=loc_reason,
                evidence={"location_code": loc_code, "location_text": loc_text},
                evidence_level="hard_structured",
                reason="报告使用了当前结构化位置算法未单独建模的胰腺亚区表述，暂按相容部位处理。",
                suggestion="如需精细区分胰颈、钩突或壶腹周围病变，建议后续升级定位算法并进行人工验证。",
            )
        )


def check_description_impression(sections: dict[str, str], flags: list[QCFlag]) -> None:
    desc = norm_text(sections["description"])
    imp = norm_text(sections["diagnostic_opinion"])
    if any(w in desc for w in ["未见明确血管侵犯", "血管未见受侵", "动脉：（－）", "静脉：（－）"]) and any(
        w in imp for w in ["血管侵犯", "侵犯血管", "血管受侵"]
    ):
        flags.append(
            QCFlag(
                flag_id="",
                module="consistency_checker",
                error_type="description_impression_conflict",
                severity="major",
                section="放射学诊断",
                current_text=sections["diagnostic_opinion"],
                evidence={"description_excerpt": sections["description"][:500]},
                evidence_level="text_consistency",
                reason="影像描述倾向血管阴性，但诊断意见出现血管侵犯结论。",
                suggestion="建议核对诊断意见中的血管侵犯表述是否有正文支持。",
            )
        )


def add_upstream_flag(
    flags: list[QCFlag],
    error_type: str,
    severity: str,
    evidence: dict[str, Any],
    reason: str,
    suggestion: str,
    suspected_error_source: str,
    source_confidence: str = "medium",
    evidence_level: str = "hard_structured",
) -> None:
    flags.append(
        QCFlag(
            flag_id="",
            module="upstream_checker",
            error_type=error_type,
            severity=severity,
            section="上游证据",
            current_text="",
            evidence=evidence,
            evidence_level=evidence_level,
            reason=reason,
            suggestion=suggestion,
            suspected_error_source=suspected_error_source,
            source_confidence=source_confidence,
        )
    )


def check_upstream_reliability(structured: dict[str, Any], debug: dict[str, Any] | None, flags: list[QCFlag]) -> None:
    case_info = structured.get("case_info") or {}
    lesion = structured.get("lesion") or {}
    debug = debug or {}

    if case_info.get("data_valid") is False or case_info.get("warnings"):
        add_upstream_flag(
            flags,
            error_type="upstream_reliability_warning",
            severity="major",
            evidence={"data_valid": case_info.get("data_valid"), "warnings": case_info.get("warnings")},
            reason="病例输入质控存在 warning 或 data_valid=false，报告证据链可能不可靠。",
            suggestion="建议先核对输入数据完整性和预处理日志，再解释报告错误来源。",
            suspected_error_source="input_phase_issue",
            source_confidence="high",
        )

    missing = []
    for key in ["has_image_a", "has_image_v", "has_tumor_a"]:
        if case_info.get(key) is False:
            missing.append(key)
    if missing:
        add_upstream_flag(
            flags,
            error_type="upstream_reliability_warning",
            severity="major",
            evidence={"missing_or_false": missing},
            reason="关键图像期相或肿瘤 mask 缺失，后续结构化结果和报告可能受影响。",
            suggestion="建议复核 A/V 期图像和 tumor mask 是否存在、是否配对正确。",
            suspected_error_source="input_phase_issue",
            source_confidence="high",
        )

    volume = lesion.get("volume_ml")
    if lesion.get("present") and isinstance(volume, (int, float)) and (volume < 0.05 or volume > 300):
        add_upstream_flag(
            flags,
            error_type="upstream_reliability_warning",
            severity="major",
            evidence={"lesion.volume_ml": volume},
            reason="肿瘤体积极端异常，可能提示肿瘤分割过小、过大或包含非目标区域。",
            suggestion="建议人工查看 tumor mask 或重跑分割。",
            suspected_error_source="segmentation_issue",
            source_confidence="medium",
        )

    if lesion.get("present") and lesion.get("location_code") == "unknown":
        add_upstream_flag(
            flags,
            error_type="upstream_reliability_warning",
            severity="minor",
            evidence={"location_code": lesion.get("location_code"), "location_text": lesion.get("location_text")},
            reason="存在肿瘤但位置分类为 unknown，可能影响报告部位和 RAG 检索。",
            suggestion="建议复核 pancreas/tumor mask 或位置特征计算。",
            suspected_error_source="feature_extraction_issue",
            source_confidence="medium",
        )

    density = debug.get("density_features") or {}
    if density.get("unknown_reasons"):
        add_upstream_flag(
            flags,
            error_type="upstream_reliability_warning",
            severity="minor",
            evidence={"density_unknown_reasons": density.get("unknown_reasons")},
            reason="密度/强化特征存在 unknown reason，诊断意见中的强化模式可能不稳定。",
            suggestion="建议复核期相、图像强度或肿瘤/胰腺 mask。",
            suspected_error_source="feature_extraction_issue",
            source_confidence="medium",
        )

    for group_name in ["artery", "vein"]:
        for vessel, item in (structured.get(group_name) or {}).items():
            if not isinstance(item, dict) or vessel == "arterial_variant":
                continue
            dist = item.get("min_distance_mm")
            contact = item.get("contact")
            angle = item.get("contact_angle_deg")
            status = item.get("status")
            if contact is True and isinstance(dist, (int, float)) and dist > 5:
                add_upstream_flag(
                    flags,
                    error_type="feature_consistency_warning",
                    severity="major",
                    evidence={"vessel": vessel, "contact": contact, "min_distance_mm": dist, "status": status},
                    reason="血管 contact=true 但最小距离较大，提示血管距离/接触特征可能不一致。",
                    suggestion="建议复核对应血管 mask、肿瘤 mask 和接触距离计算。",
                    suspected_error_source="feature_extraction_issue",
                    source_confidence="medium",
                )
            if contact is False and isinstance(dist, (int, float)) and dist == 0 and status not in ["可疑接触", "接触", "侵犯", "包绕", "狭窄", "闭塞"]:
                add_upstream_flag(
                    flags,
                    error_type="feature_consistency_warning",
                    severity="major",
                    evidence={"vessel": vessel, "contact": contact, "min_distance_mm": dist, "status": status},
                    reason="血管 contact=false 但最小距离为 0，提示接触特征可能自相矛盾。",
                    suggestion="建议复核对应血管 mask、肿瘤 mask 和接触规则阈值。",
                    suspected_error_source="feature_extraction_issue",
                    source_confidence="medium",
                )
            if contact is True and angle is None:
                add_upstream_flag(
                    flags,
                    error_type="feature_consistency_warning",
                    severity="minor",
                    evidence={"vessel": vessel, "contact": contact, "contact_angle_deg": angle, "status": status},
                    reason="血管提示接触但接触角缺失，血管受累等级可能不完整。",
                    suggestion="建议检查血管中心线/接触角计算是否成功。",
                    suspected_error_source="feature_extraction_issue",
                    source_confidence="low",
                )

    extra = (structured.get("other_findings") or {}).get("extra_pancreatic_predictions") or {}
    if extra.get("available") is False:
        add_upstream_flag(
            flags,
            error_type="upstream_reliability_warning",
            severity="minor",
            evidence={"extra_pancreatic_predictions.available": extra.get("available"), "method": extra.get("method"), "model": extra.get("model")},
            reason="胰外模型预测不可用，胰外阴性/阳性结论的模型辅助证据不足。",
            suggestion="建议避免将胰外模型输出作为可靠阴性证据；必要时重跑胰外模型或人工复核。",
            suspected_error_source="model_assisted_prediction_issue",
            source_confidence="high",
            evidence_level="model_assisted",
        )
    if extra.get("quality_notes"):
        add_upstream_flag(
            flags,
            error_type="upstream_reliability_warning",
            severity="minor",
            evidence={"quality_notes": extra.get("quality_notes")},
            reason="胰外模型输出包含质量提示，相关胰外发现需谨慎解释。",
            suggestion="建议人工复核胰外模型 montage 或原图。",
            suspected_error_source="model_assisted_prediction_issue",
            source_confidence="medium",
            evidence_level="model_assisted",
        )


def extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(raw[start : end + 1])
        except Exception:
            return {}
    return {}


def compact_structured_for_llm(structured: dict[str, Any]) -> dict[str, Any]:
    def vessel_core(group: dict[str, Any] | None) -> dict[str, Any]:
        out = {}
        for name, item in (group or {}).items():
            if not isinstance(item, dict) or name == "arterial_variant":
                continue
            out[name] = {
                "status": item.get("status"),
                "contact": item.get("contact"),
                "contact_angle_deg": item.get("contact_angle_deg"),
                "stenosis_grade": item.get("stenosis_grade"),
                "main_relation": item.get("main_relation"),
                "lumen_status": item.get("lumen_status"),
            }
        return out

    other = structured.get("other_findings") or {}
    preds = other.get("extra_pancreatic_predictions") or {}
    pancreas = structured.get("pancreas") or {}
    keep = {
        "case_info": {"case_id": (structured.get("case_info") or {}).get("case_id")},
        "lesion": structured.get("lesion", {}),
        "pancreas": {
            "pancreatic_duct_status": pancreas.get("pancreatic_duct_status"),
            "pancreatic_duct_upstream_dilation": pancreas.get("pancreatic_duct_upstream_dilation"),
            "pancreatic_duct_text": pancreas.get("pancreatic_duct_text"),
        },
        "artery": vessel_core(structured.get("artery")),
        "vein": vessel_core(structured.get("vein")),
        "adjacent_organs": structured.get("adjacent_organs", {}),
        "other_findings": {
            "lymph_nodes": other.get("lymph_nodes"),
            "liver_lesion": other.get("liver_lesion"),
            "bile_duct_status": other.get("bile_duct_status"),
            "bile_duct_upstream_dilation": other.get("bile_duct_upstream_dilation"),
            "bile_duct_text": other.get("bile_duct_text"),
            "extra_pancreatic_predictions": {
                "label_liver_mets": preds.get("label_liver_mets"),
                "label_ln": preds.get("label_ln"),
                "label_ascites": preds.get("label_ascites"),
                "pancreatic_duct": preds.get("pancreatic_duct"),
                "bile_duct": preds.get("bile_duct"),
                "extra_items": preds.get("extra_items"),
            },
        },
    }
    return keep


def call_openai_compatible(prompt: str, timeout: int | None = None) -> str:
    if timeout is None:
        timeout = int(os.getenv("LLM_TIMEOUT", "180"))
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "EMPTY")
    model = os.getenv("LLM_MODEL", "Kimi-K2.6")
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "4096")),
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an evidence-grounded quality-control checker for Chinese PDAC CT reports. "
                    "You are not making a new imaging diagnosis. Do not think step by step. "
                    "Do not explain. Return strict JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:1000]}") from exc
    message = data.get("choices", [{}])[0].get("message", {})
    content = message.get("content")
    if content:
        return str(content).strip()
    if os.getenv("LLM_ALLOW_REASONING_FALLBACK", "0") == "1":
        return str(message.get("reasoning_content") or "").strip()
    return ""


def build_llm_prompt(case_id: str, structured: dict[str, Any], sections: dict[str, str]) -> str:
    return f"""
Task: Check whether the generated Chinese CT report is supported by the structured evidence.

Rules:
0. Do not provide reasoning, analysis, markdown, or explanations. Output only the final JSON object.
1. Do not create a new diagnosis.
2. Only flag clinically meaningful issues.
3. Focus on these error types:
   - unsupported_diagnostic_claim
   - description_impression_conflict
   - uncertainty_escalation
   - major_omission
   - vascular_overstatement
4. Use severity "minor", "major", or "critical".
5. Evidence levels:
   - hard_structured: lesion size/location, vessel contact/angle/stenosis/occlusion, duct dilation from structured geometry/rules.
   - model_assisted: extra-pancreatic VLM/LLM predictions such as liver metastasis, lymph node, ascites, extra_items. These are not gold-standard negative evidence.
   - text_consistency: contradiction between description and diagnostic opinion.
6. Do not mark conflicts based only on model_assisted evidence as critical. Use model_evidence_mismatch when extra-pancreatic model evidence does not support a report claim.
7. Return strict JSON with this schema:
{{
  "flags": [
    {{
      "error_type": "...",
      "severity": "major",
      "section": "description or diagnostic_opinion",
      "current_text": "short exact or near-exact report phrase",
      "evidence_level": "hard_structured or model_assisted or text_consistency",
      "evidence_text": "short structured/report evidence in Chinese",
      "reason": "Chinese reason",
      "suggestion": "Chinese suggestion"
    }}
  ]
}}

Case ID: {case_id}

Structured evidence JSON:
{json.dumps(compact_structured_for_llm(structured), ensure_ascii=False, indent=2)}

Report description:
{sections["description"]}

Diagnostic opinion:
{sections["diagnostic_opinion"]}
""".strip()


def check_llm_semantic(case_id: str, structured: dict[str, Any], sections: dict[str, str], flags: list[QCFlag]) -> dict[str, Any]:
    meta: dict[str, Any] = {"enabled": True, "error": "", "raw_response": ""}
    try:
        raw = call_openai_compatible(build_llm_prompt(case_id, structured, sections))
        meta["raw_response"] = raw
        obj = extract_json_object(raw)
        llm_flags = obj.get("flags", [])
        if not isinstance(llm_flags, list):
            llm_flags = []
        for item in llm_flags:
            if not isinstance(item, dict):
                continue
            error_type = str(item.get("error_type") or "llm_semantic_issue")
            severity = str(item.get("severity") or "major").lower()
            if severity not in SEVERITY_RANK or severity == "pass":
                severity = "major"
            evidence_level = str(item.get("evidence_level") or "").strip()
            if evidence_level not in {"hard_structured", "model_assisted", "text_consistency"}:
                if error_type == "model_evidence_mismatch":
                    evidence_level = "model_assisted"
                elif error_type == "description_impression_conflict":
                    evidence_level = "text_consistency"
                else:
                    evidence_level = "hard_structured"
            if evidence_level == "model_assisted" and severity == "critical":
                severity = "major"
            flags.append(
                QCFlag(
                    flag_id="",
                    module="llm_semantic_checker",
                    error_type=error_type,
                    severity=severity,
                    section=str(item.get("section") or ""),
                    current_text=str(item.get("current_text") or ""),
                    evidence=item.get("evidence") if isinstance(item.get("evidence"), dict) else {"detail": item.get("evidence_text") or item.get("evidence")},
                    evidence_level=evidence_level,
                    reason=str(item.get("reason") or ""),
                    suggestion=str(item.get("suggestion") or ""),
                )
            )
    except (urllib.error.URLError, TimeoutError, Exception) as exc:
        meta["error"] = str(exc)
    return meta


def dedupe_flags(flags: list[QCFlag]) -> list[QCFlag]:
    seen = set()
    out = []
    for flag in flags:
        key = (flag.error_type, flag.severity, flag.section, flag.current_text[:80])
        if key in seen:
            continue
        seen.add(key)
        out.append(flag)
    return out


def assign_flag_ids(flags: list[QCFlag]) -> None:
    for idx, flag in enumerate(flags, 1):
        flag.flag_id = f"F{idx:03d}"


def apply_action_policy(flags: list[QCFlag]) -> None:
    for flag in flags:
        if flag.suspected_error_source in {"segmentation_issue", "input_phase_issue", "feature_extraction_issue", "model_assisted_prediction_issue"}:
            flag.fix_policy = "manual_review_required" if flag.severity in {"major", "critical"} else "suggestion_only"
            flag.recommended_action = "upstream_review"
        elif flag.severity == "minor":
            if flag.error_type in {"style_issue", "format_issue", "location_granularity_note"}:
                flag.fix_policy = "auto_fix_allowed"
                flag.recommended_action = "auto_fix"
            else:
                flag.fix_policy = "suggestion_only"
                flag.recommended_action = "review_optional"
        elif flag.severity == "major":
            flag.fix_policy = "suggestion_only"
            flag.recommended_action = "manual_review"
        elif flag.severity == "critical":
            flag.fix_policy = "manual_review_required"
            flag.recommended_action = "manual_review"
        else:
            flag.fix_policy = "suggestion_only"
            flag.recommended_action = "pass"


def overall_recommended_action(flags: list[QCFlag]) -> str:
    if not flags:
        return "pass"
    if any(f.recommended_action == "manual_review" or f.severity == "critical" for f in flags):
        return "manual_review"
    if any(f.recommended_action == "upstream_review" for f in flags):
        return "upstream_review"
    if any(f.recommended_action == "auto_fix" for f in flags):
        return "auto_fix"
    return "review_optional"


def derive_qc_status(flags: list[QCFlag], action: str) -> str:
    if not flags:
        return "pass"
    if action == "manual_review":
        return "review_required"
    if action == "upstream_review":
        if all(f.module == "upstream_checker" and f.severity == "minor" for f in flags):
            return "note"
        return "warning"
    if action in {"auto_fix", "review_optional"}:
        return "warning"
    return "pass"


def summarize(case_id: str, flags: list[QCFlag]) -> dict[str, Any]:
    apply_action_policy(flags)
    assign_flag_ids(flags)
    max_sev = "pass"
    for flag in flags:
        if SEVERITY_RANK[flag.severity] > SEVERITY_RANK[max_sev]:
            max_sev = flag.severity
    n_minor = sum(f.severity == "minor" for f in flags)
    n_major = sum(f.severity == "major" for f in flags)
    n_critical = sum(f.severity == "critical" for f in flags)
    evidence_level_counts: dict[str, int] = {}
    suspected_source_counts: dict[str, int] = {}
    for f in flags:
        evidence_level_counts[f.evidence_level] = evidence_level_counts.get(f.evidence_level, 0) + 1
        suspected_source_counts[f.suspected_error_source] = suspected_source_counts.get(f.suspected_error_source, 0) + 1
    action = overall_recommended_action(flags)
    status = derive_qc_status(flags, action)
    if max_sev == "pass":
        summary = "未发现规则可识别的明显质控问题。"
    elif status == "note":
        summary = f"发现 {len(flags)} 个低风险证据链备注：minor {n_minor}，major {n_major}，critical {n_critical}。"
    elif status == "review_required":
        summary = f"发现 {len(flags)} 个需人工复核的质控提示：minor {n_minor}，major {n_major}，critical {n_critical}。"
    else:
        summary = f"发现 {len(flags)} 个质控提示：minor {n_minor}，major {n_major}，critical {n_critical}。"
    has_report_level_issue = any(
        f.suspected_error_source == "report_generation" or f.evidence_level == "text_consistency"
        for f in flags
    )
    has_hard_evidence_issue = any(f.evidence_level == "hard_structured" and f.module != "upstream_checker" for f in flags)
    has_model_assisted_issue = any(f.evidence_level == "model_assisted" and f.module != "upstream_checker" for f in flags)
    has_upstream_note = any(f.module == "upstream_checker" for f in flags)
    return {
        "case_id": case_id,
        "qc_status": status,
        "overall_severity": max_sev,
        "qc_score": max(0, 100 - n_minor * 5 - n_major * 18 - n_critical * 35),
        "need_manual_review": max_sev in {"major", "critical"},
        "auto_fix_allowed": action == "auto_fix",
        "recommended_action": action,
        "has_report_level_issue": has_report_level_issue,
        "has_hard_evidence_issue": has_hard_evidence_issue,
        "has_model_assisted_issue": has_model_assisted_issue,
        "has_upstream_note": has_upstream_note,
        "summary": summary,
        "n_minor": n_minor,
        "n_major": n_major,
        "n_critical": n_critical,
        "evidence_level_counts": evidence_level_counts,
        "suspected_source_counts": suspected_source_counts,
        "flags": [asdict(f) for f in flags],
    }


def run_one(
    output_dir: Path,
    case_id: str,
    enable_llm: bool = False,
    llm_only: bool = False,
    skip_upstream: bool = False,
    upstream_only: bool = False,
) -> dict[str, Any]:
    structured_path = output_dir / "structured" / f"{case_id}.json"
    text_path = output_dir / "text" / f"{case_id}.txt"
    debug_path = output_dir / "debug" / f"{case_id}_features.json"
    structured = json.loads(structured_path.read_text(encoding="utf-8"))
    sections = split_report_sections(load_text(text_path))
    debug = None
    if debug_path.exists():
        try:
            debug = json.loads(debug_path.read_text(encoding="utf-8"))
        except Exception:
            debug = None
    flags: list[QCFlag] = []
    if not skip_upstream:
        check_upstream_reliability(structured, debug, flags)
    if not llm_only and not upstream_only:
        check_lesion(structured, sections, flags)
        check_vessels(structured, sections, flags)
        check_pv_smv_confluence_consistency(structured, flags)
        check_arterial_variant(structured, sections, flags)
        check_ducts(structured, sections, flags)
        check_extrapancreatic(structured, sections, flags)
        check_description_impression(sections, flags)
    llm_meta = {"enabled": False, "error": "", "raw_response": ""}
    if (enable_llm or llm_only) and not upstream_only:
        llm_meta = check_llm_semantic(case_id, structured, sections, flags)
    flags = dedupe_flags(flags)
    result = summarize(case_id, flags)
    result["input_paths"] = {"structured": str(structured_path), "text": str(text_path), "debug": str(debug_path) if debug_path.exists() else None}
    result["llm_qc"] = llm_meta
    return result


def discover_cases(output_dir: Path) -> list[str]:
    structured_dir = output_dir / "structured"
    text_dir = output_dir / "text"
    cases = []
    for p in sorted(structured_dir.glob("*.json")):
        if (text_dir / f"{p.stem}.txt").exists():
            cases.append(p.stem)
    return cases


def write_summary_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        "case_id",
        "qc_status",
        "overall_severity",
        "qc_score",
        "need_manual_review",
        "auto_fix_allowed",
        "recommended_action",
        "has_report_level_issue",
        "has_hard_evidence_issue",
        "has_model_assisted_issue",
        "has_upstream_note",
        "n_minor",
        "n_major",
        "n_critical",
        "evidence_level_counts",
        "suspected_source_counts",
        "summary",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            row = {k: r.get(k) for k in fields}
            row["evidence_level_counts"] = json.dumps(row.get("evidence_level_counts") or {}, ensure_ascii=False)
            row["suspected_source_counts"] = json.dumps(row.get("suspected_source_counts") or {}, ensure_ascii=False)
            writer.writerow(row)


def conservative_minor_autofix(text: str) -> tuple[str, list[dict[str, str]]]:
    original = text
    log: list[dict[str, str]] = []
    revised = text.replace("\r\n", "\n").replace("\r", "\n")
    revised = re.sub(r"[ \t]+", " ", revised)
    revised = re.sub(r"\n{3,}", "\n\n", revised)
    revised = re.sub(r"。{2,}", "。", revised)
    revised = re.sub(r"；{2,}", "；", revised)
    revised = re.sub(r"，{2,}", "，", revised)
    revised = re.sub(r"\s+([。；，、：])", r"\1", revised)
    revised = re.sub(r"([。；，、：])\s+", r"\1", revised)
    if revised != original:
        log.append(
            {
                "operation": "format_normalization",
                "scope": "whole_report",
                "description": "Normalized whitespace, repeated punctuation, and line breaks only; no medical facts were changed.",
            }
        )
    return revised, log


def write_autofix_outputs(qc_dir: Path, output_dir: Path, results: list[dict[str, Any]]) -> None:
    report_dir = qc_dir / "autofix_reports"
    log_dir = qc_dir / "revision_logs"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        if result.get("recommended_action") != "auto_fix" or not result.get("auto_fix_allowed"):
            continue
        case_id = result["case_id"]
        src = output_dir / "text" / f"{case_id}.txt"
        if not src.exists():
            continue
        revised, log = conservative_minor_autofix(src.read_text(encoding="utf-8", errors="replace"))
        if not log:
            log = [{"operation": "none", "scope": "whole_report", "description": "No conservative minor autofix was needed."}]
        (report_dir / f"{case_id}.txt").write_text(revised, encoding="utf-8")
        (log_dir / f"{case_id}.json").write_text(
            json.dumps({"case_id": case_id, "source_report": str(src), "operations": log}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run sidecar QC on generated PDAC CT reports.")
    parser.add_argument("--output_dir", required=True, help="Existing report output dir containing structured/ and text/.")
    parser.add_argument("--case_id", help="Run a single case id.")
    parser.add_argument("--limit", type=int, help="Maximum number of cases.")
    parser.add_argument("--qc_dir", help="Directory for QC outputs. Defaults to <output_dir>/qc_results.")
    parser.add_argument("--dry_run", action="store_true", help="Print results without writing files.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing QC outputs.")
    parser.add_argument("--enable_llm", action="store_true", help="Enable LLM semantic QC in addition to rule checks.")
    parser.add_argument("--llm_only", action="store_true", help="Run only LLM semantic QC for ablation.")
    parser.add_argument("--upstream_only", action="store_true", help="Run only upstream reliability/source-attribution checks for ablation.")
    parser.add_argument("--skip_upstream", action="store_true", help="Disable upstream reliability/source-attribution checks.")
    parser.add_argument("--autofix_minor", action="store_true", help="Write conservative minor-format autofix reports when safe. Never overwrites original reports.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    qc_dir = Path(args.qc_dir) if args.qc_dir else output_dir / "qc_results"
    cases = [args.case_id] if args.case_id else discover_cases(output_dir)
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No cases found. Need matching structured/<case>.json and text/<case>.txt")

    results = [
        run_one(
            output_dir,
            case_id,
            enable_llm=args.enable_llm,
            llm_only=args.llm_only,
            skip_upstream=args.skip_upstream,
            upstream_only=args.upstream_only,
        )
        for case_id in cases
    ]
    print(json.dumps(results[0] if len(results) == 1 else results, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    qc_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = qc_dir / "qc_results.jsonl"
    csv_path = qc_dir / "qc_summary.csv"
    if not args.overwrite and (jsonl_path.exists() or csv_path.exists()):
        raise SystemExit(f"QC outputs already exist in {qc_dir}; pass --overwrite to replace.")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_summary_csv(csv_path, results)
    if args.autofix_minor:
        write_autofix_outputs(qc_dir, output_dir, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
