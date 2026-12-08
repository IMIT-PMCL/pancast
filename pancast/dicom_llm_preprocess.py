from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pydicom

from dicom_preprocess import (
    build_case_meta,
    convert_series_to_nifti_from_files,
    extract_patient_id_from_series_list,
    get_orientation_tag,
    normalize_str,
    safe_get,
    save_json,
    to_float,
    to_int,
)


DEFAULT_MODELS = ["GLM-5.1", "Kimi-K2.6", "Qwen3.5-397B-A17B"]
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY = ""

EXCLUDE_KEYWORDS = [
    "MIP",
    "MINIP",
    "VR",
    "VRT",
    "3D",
    "SCOUT",
    "TOPO",
    "LOCALIZER",
    "LOC",
    "COR",
    "CORONAL",
    "SAG",
    "SAGITTAL",
    "MPR",
    "CPR",
    "重建",
    "冠状",
    "矢状",
    "定位",
]

ARTERIAL_KEYWORDS = [
    "ARTERIAL",
    "ARTERY",
    "CTA",
    "A PHASE",
    "AP",
    "动脉",
    "动脉期",
]

VENOUS_KEYWORDS = [
    "PORTAL",
    "VENOUS",
    "PV",
    "VP",
    "PVP",
    "门脉",
    "门静脉",
    "静脉",
    "静脉期",
    "实质期",
]


def _json_default(obj):
    try:
        return str(obj)
    except Exception:
        return None


def _is_dicom_file(path: str) -> bool:
    try:
        pydicom.dcmread(path, stop_before_pixels=True, force=True)
        return True
    except Exception:
        return False


def _safe_list(x) -> List[str]:
    try:
        return [str(v) for v in x]
    except Exception:
        return []


def _series_text(meta: Dict) -> str:
    parts = [
        meta.get("series_description", ""),
        meta.get("protocol_name", ""),
        meta.get("study_description", ""),
        " ".join(meta.get("image_type", []) or []),
    ]
    return " ".join([normalize_str(x) for x in parts if normalize_str(x)]).upper()


def _has_any(text: str, keywords: Sequence[str]) -> bool:
    u = text.upper()
    return any(k.upper() in u for k in keywords)


def _explicit_phase_hint(meta: Dict) -> str:
    text = _series_text(meta)
    # Scanner protocol names often use compact labels such as A~CTA/V~CTA.
    # Treat those as stronger evidence than the generic token "CTA".
    if re.search(r"(^|[^A-Z0-9])A\s*[~_\-/ ]\s*CTA([^A-Z0-9]|$)", text):
        return "arterial"
    if re.search(r"(^|[^A-Z0-9])V\s*[~_\-/ ]\s*CTA([^A-Z0-9]|$)", text):
        return "venous"
    if re.search(r"(^|[^A-Z0-9])(ARTERIAL|A\s*PHASE|AP)([^A-Z0-9]|$)", text):
        return "arterial"
    if re.search(r"(^|[^A-Z0-9])(VENOUS|PORTAL|PVP|VP|PV)([^A-Z0-9]|$)", text):
        return "venous"
    return ""


def _has_phase_keyword(text: str, phase: str) -> bool:
    synthetic = {"series_description": text, "protocol_name": "", "study_description": "", "image_type": []}
    hint = _explicit_phase_hint(synthetic)
    if phase == "arterial":
        return hint == "arterial" or _has_any(text, ["ARTERIAL", "ARTERY", "A PHASE", "AP"])
    return hint == "venous" or _has_any(text, ["PORTAL", "VENOUS", "PVP", "VP", "PV"])


def _extract_series_meta(ds, fp: str) -> Dict:
    return {
        "series_instance_uid": normalize_str(safe_get(ds, "SeriesInstanceUID", "")),
        "series_number": safe_get(ds, "SeriesNumber", None),
        "series_number_int": to_int(safe_get(ds, "SeriesNumber", None), None),
        "series_description": normalize_str(safe_get(ds, "SeriesDescription", "")),
        "protocol_name": normalize_str(safe_get(ds, "ProtocolName", "")),
        "study_description": normalize_str(safe_get(ds, "StudyDescription", "")),
        "modality": normalize_str(safe_get(ds, "Modality", "")),
        "image_type": _safe_list(safe_get(ds, "ImageType", [])),
        "body_part_examined": normalize_str(safe_get(ds, "BodyPartExamined", "")),
        "acquisition_time": normalize_str(safe_get(ds, "AcquisitionTime", "")),
        "content_time": normalize_str(safe_get(ds, "ContentTime", "")),
        "series_time": normalize_str(safe_get(ds, "SeriesTime", "")),
        "study_date": normalize_str(safe_get(ds, "StudyDate", "")),
        "study_time": normalize_str(safe_get(ds, "StudyTime", "")),
        "patient_id": normalize_str(safe_get(ds, "PatientID", "")),
        "patient_name": str(safe_get(ds, "PatientName", "")).replace("^", ""),
        "patient_sex": normalize_str(safe_get(ds, "PatientSex", "")),
        "patient_age": normalize_str(safe_get(ds, "PatientAge", "")),
        "accession_number": normalize_str(safe_get(ds, "AccessionNumber", "")),
        "slice_thickness": safe_get(ds, "SliceThickness", None),
        "slice_thickness_float": to_float(safe_get(ds, "SliceThickness", None), None),
        "spacing_between_slices": safe_get(ds, "SpacingBetweenSlices", None),
        "pixel_spacing": list(safe_get(ds, "PixelSpacing", [])) if safe_get(ds, "PixelSpacing", None) else [],
        "rows": safe_get(ds, "Rows", None),
        "columns": safe_get(ds, "Columns", None),
        "kvp": safe_get(ds, "KVP", None),
        "convolution_kernel": normalize_str(safe_get(ds, "ConvolutionKernel", "")),
        "contrast_bolus_agent": normalize_str(safe_get(ds, "ContrastBolusAgent", "")),
        "contrast_bolus_route": normalize_str(safe_get(ds, "ContrastBolusRoute", "")),
        "example_file": fp,
        "series_dir": os.path.dirname(fp),
    }


def scan_series(case_root_dir: str) -> List[Dict]:
    series_files: Dict[str, List[str]] = defaultdict(list)
    series_meta: Dict[str, Dict] = {}
    series_sizes: Dict[str, "Counter"] = defaultdict(Counter)

    for root, _, files in os.walk(case_root_dir):
        for name in files:
            fp = os.path.join(root, name)
            if not _is_dicom_file(fp):
                continue
            try:
                ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
            except Exception:
                continue
            uid = normalize_str(safe_get(ds, "SeriesInstanceUID", ""))
            if not uid:
                continue
            series_files[uid].append(fp)
            # Track in-plane size per file so ranking can use the DOMINANT coherent volume, not the
            # raw file count. A "series" (single SeriesInstanceUID) that is really a jumble of many
            # sizes (mixed/derived images) or a huge low-slice reformat is thereby demoted.
            r = to_int(safe_get(ds, "Rows", None), None)
            c = to_int(safe_get(ds, "Columns", None), None)
            if r is not None and c is not None:
                series_sizes[uid][(int(r), int(c))] += 1
            if uid not in series_meta:
                series_meta[uid] = _extract_series_meta(ds, fp)

    out = []
    for uid, files in series_files.items():
        meta = dict(series_meta[uid])
        meta["files"] = files
        meta["num_files"] = len(files)
        # Dominant in-plane size group = the actual reconstructable volume.
        sizes = series_sizes.get(uid) or Counter()
        if sizes:
            dom_size, dom_count = sizes.most_common(1)[0]
            meta["rows"], meta["columns"] = dom_size[0], dom_size[1]
            meta["num_files_dominant"] = int(dom_count)
            meta["dominant_size_frac"] = float(dom_count) / max(1, len(files))
            meta["distinct_size_count"] = len(sizes)
        else:
            meta["num_files_dominant"] = len(files)
            meta["dominant_size_frac"] = 1.0
            meta["distinct_size_count"] = 1
        meta["orientation_tag"] = get_orientation_tag(meta)
        text = _series_text(meta)
        meta["has_exclude_keyword"] = _has_any(text, EXCLUDE_KEYWORDS)
        meta["is_axial_like"] = meta["orientation_tag"] == "AXIAL_OR_UNKNOWN"
        out.append(meta)

    out.sort(key=lambda x: (x.get("series_number_int") if x.get("series_number_int") is not None else 999999, -x.get("num_files", 0)))
    return out


def rule_score(meta: Dict, phase: str, thin_slice_max_mm: float) -> int:
    score = 0
    text = _series_text(meta)
    explicit_hint = _explicit_phase_hint(meta)
    thickness = meta.get("slice_thickness_float")
    # Rank on the dominant coherent volume (see scan_series), not the raw file count: a 100-file
    # "series" that is really 8 usable slices + 92 mixed junk must not look like a 100-slice volume.
    num_files = int(meta.get("num_files_dominant") or meta.get("num_files") or 0)
    dominant_frac = float(meta.get("dominant_size_frac", 1.0) or 1.0)
    distinct_sizes = int(meta.get("distinct_size_count", 1) or 1)
    rows = int(meta.get("rows") or 0)
    cols = int(meta.get("columns") or 0)
    image_type = " ".join(meta.get("image_type", []) or []).upper()

    if normalize_str(meta.get("modality")) == "CT":
        score += 20
    else:
        score -= 100
    if thickness is not None and thickness <= thin_slice_max_mm:
        score += 120
        if thickness <= 1.5:
            score += 30
    else:
        score -= 180
    if num_files >= 250:
        score += 45
    elif num_files >= 120:
        score += 30
    elif num_files >= 60:
        score += 10
    elif num_files >= 40:
        score -= 50
    else:
        # A primary pancreatic-protocol axial volume has many slices; <40 is almost always a
        # localizer/reformat/secondary capture, not a volume to segment.
        score -= 250
    if rows >= 256 and cols >= 256:
        score += 15
    # Huge in-plane matrices (>=1000, e.g. 1024x1024) are almost always MPR/VR reformats or
    # secondary screen captures, not the primary axial acquisition (typically 512, sometimes 768).
    if rows >= 1000 or cols >= 1000:
        score -= 150
    # A single SeriesInstanceUID whose files are a jumble of many in-plane sizes is not a coherent
    # volume (mixed/derived series). Demote hard so it is never chosen as an A/V phase.
    if distinct_sizes >= 4 and dominant_frac < 0.6:
        score -= 250
    elif dominant_frac < 0.6:
        score -= 120
    if meta.get("is_axial_like"):
        score += 20
    else:
        score -= 80
    if meta.get("has_exclude_keyword"):
        score -= 120
    if "DERIVED" in image_type or "SECONDARY" in image_type:
        score -= 40
    if "LUNG" in text or "肺" in text or "LUNG" in normalize_str(meta.get("convolution_kernel", "")).upper():
        score -= 120
    if "DELAY" in text or "延迟" in text:
        score -= 70
    if "SOFT" in text or "STANDARD" in text or "ABD" in text or "AIIR" in text:
        score += 20

    if phase == "arterial":
        if explicit_hint == "arterial":
            score += 260
        elif explicit_hint == "venous":
            score -= 260
        if _has_phase_keyword(text, "arterial"):
            score += 140
        if _has_phase_keyword(text, "venous"):
            score -= 40
    else:
        if explicit_hint == "venous":
            score += 260
        elif explicit_hint == "arterial":
            score -= 260
        if _has_phase_keyword(text, "venous"):
            score += 140
        if _has_phase_keyword(text, "arterial"):
            score -= 40

    return int(score)


def _candidate_public(meta: Dict) -> Dict:
    keys = [
        "candidate_id",
        "series_number",
        "series_instance_uid",
        "series_description",
        "protocol_name",
        "study_description",
        "image_type",
        "slice_thickness_float",
        "spacing_between_slices",
        "pixel_spacing",
        "num_files",
        "num_files_dominant",
        "dominant_size_frac",
        "distinct_size_count",
        "rows",
        "columns",
        "orientation_tag",
        "acquisition_time",
        "series_time",
        "content_time",
        "body_part_examined",
        "contrast_bolus_agent",
        "rule_score_arterial",
        "rule_score_venous",
        "explicit_phase_hint",
        "series_dir",
    ]
    return {k: meta.get(k) for k in keys}


def filter_candidates(series_list: List[Dict], thin_slice_max_mm: float, max_candidates: int) -> List[Dict]:
    candidates = []
    for i, meta in enumerate(series_list, start=1):
        item = dict(meta)
        item["candidate_id"] = f"S{i:03d}"
        item["explicit_phase_hint"] = _explicit_phase_hint(item)
        item["rule_score_arterial"] = rule_score(item, "arterial", thin_slice_max_mm)
        item["rule_score_venous"] = rule_score(item, "venous", thin_slice_max_mm)
        candidates.append(item)

    # Keep enough context for LLM, but avoid localizer/3D clutter unless scores are high.
    candidates.sort(
        key=lambda x: (
            max(x["rule_score_arterial"], x["rule_score_venous"]),
            x.get("num_files_dominant", x.get("num_files", 0)),
        ),
        reverse=True,
    )
    return candidates[:max_candidates]


def _extract_json(text: str) -> Dict:
    raw = str(text or "").strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.I).strip()
    raw = re.sub(r"```$", "", raw).strip()
    decoder = json.JSONDecoder()
    try:
        return json.loads(raw)
    except Exception:
        pass
    start = raw.find("{")
    if start >= 0:
        obj, _ = decoder.raw_decode(raw[start:])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"无法解析模型 JSON: {raw[:500]}")


def _extract_selection_from_text(text: str) -> Dict:
    raw = str(text or "")
    try:
        return _extract_json(raw)
    except Exception:
        pass

    def find_id(patterns: Sequence[str]) -> Optional[str]:
        for pattern in patterns:
            m = re.search(pattern, raw, flags=re.I | re.S)
            if m:
                return m.group(1).upper()
        return None

    arterial = find_id(
        [
            r"arterial[^S]{0,80}(S\d{3})",
            r"动脉[^S]{0,80}(S\d{3})",
            r"A期[^S]{0,80}(S\d{3})",
            r"(S\d{3})[^。\n]{0,80}(?:动脉期|arterial)",
        ]
    )
    venous = find_id(
        [
            r"venous[^S]{0,80}(S\d{3})",
            r"portal[^S]{0,80}(S\d{3})",
            r"门脉[^S]{0,80}(S\d{3})",
            r"静脉[^S]{0,80}(S\d{3})",
            r"V期[^S]{0,80}(S\d{3})",
            r"(S\d{3})[^。\n]{0,80}(?:静脉期|门脉期|venous|portal)",
        ]
    )
    if arterial or venous:
        return {
            "arterial_candidate_id": arterial,
            "venous_candidate_id": venous,
            "arterial_confidence": 0.55 if arterial else 0.0,
            "venous_confidence": 0.55 if venous else 0.0,
            "reason": "parsed_from_free_text",
        }
    raise ValueError(f"无法从模型输出中抽取候选编号: {raw[:500]}")


def _post_chat(base_url: str, api_key: str, model: str, prompt: str, timeout: int) -> str:
    payload = {
        "model": model,
        "temperature": 0,
        "top_p": 0.1,
        "max_tokens": 4096,
        "messages": [
            {
                "role": "system",
                "content": "你是CT DICOM序列质控助手。只根据给定DICOM tag摘要判断，不要臆测。不要输出思考过程，只输出严格JSON。",
            },
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        if "response_format" not in body:
            raise RuntimeError(f"{model} HTTP {e.code}: {body[:1000]}") from e
        payload.pop("response_format", None)
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))

    msg = (obj.get("choices") or [{}])[0].get("message") or {}
    text = msg.get("content") or msg.get("reasoning_content") or ""
    return str(text).strip()


def build_prompt(candidates: List[Dict], thin_slice_max_mm: float) -> str:
    public = [_candidate_public(x) for x in candidates]
    return f"""
从候选 DICOM CT 序列中选出胰腺CTA报告所需的薄层动脉期和薄层门脉期/静脉期。
规则：只选轴位原始CT；排除localizer/MIP/VR/3D/MPR/冠状/矢状/派生图；SliceThickness <= {thin_slice_max_mm} mm 优先；lung kernel 不适合胰腺报告，除非没有其他薄层轴位；动脉期早于静脉期。
只输出 JSON，不要输出解释：
{{
  "arterial_candidate_id": "Sxxx 或 null",
  "venous_candidate_id": "Sxxx 或 null",
  "arterial_confidence": 0到1,
  "venous_confidence": 0到1,
  "reason": "简短中文理由"
}}

候选序列：
{json.dumps(public, ensure_ascii=False, indent=2, default=_json_default)}
""".strip()


def call_llm_ensemble(candidates: List[Dict], models: Sequence[str], base_url: str, api_key: str, timeout: int, thin_slice_max_mm: float) -> List[Dict]:
    prompt = build_prompt(candidates, thin_slice_max_mm)
    votes_by_model = {}

    def ask_one(model: str) -> Dict:
        item = {"model": model, "ok": False, "raw": "", "parsed": {}, "error": ""}
        try:
            raw = _post_chat(base_url, api_key, model, prompt, timeout)
            item["raw"] = raw
            item["parsed"] = _extract_selection_from_text(raw)
            item["ok"] = True
        except Exception as e:
            item["error"] = str(e)
        return item

    with ThreadPoolExecutor(max_workers=max(1, len(models))) as executor:
        future_to_model = {executor.submit(ask_one, model): model for model in models}
        for future in as_completed(future_to_model):
            model = future_to_model[future]
            try:
                votes_by_model[model] = future.result()
            except Exception as e:
                votes_by_model[model] = {"model": model, "ok": False, "raw": "", "parsed": {}, "error": str(e)}

    return [votes_by_model[model] for model in models if model in votes_by_model]


def _candidate_by_id(candidates: List[Dict]) -> Dict[str, Dict]:
    return {str(c.get("candidate_id")): c for c in candidates}


def _choose_from_votes(candidates: List[Dict], votes: List[Dict], phase: str) -> Tuple[Optional[Dict], Dict]:
    by_id = _candidate_by_id(candidates)
    key = "arterial_candidate_id" if phase == "arterial" else "venous_candidate_id"
    conf_key = "arterial_confidence" if phase == "arterial" else "venous_confidence"
    rule_key = "rule_score_arterial" if phase == "arterial" else "rule_score_venous"

    scored = Counter()
    details = []
    for vote in votes:
        parsed = vote.get("parsed") or {}
        cid = parsed.get(key)
        if cid is None:
            continue
        cid = str(cid)
        if cid not in by_id:
            continue
        try:
            conf = float(parsed.get(conf_key, 0.5))
        except Exception:
            conf = 0.5
        weight = max(0.1, min(1.0, conf))
        scored[cid] += weight
        details.append({"model": vote.get("model"), "candidate_id": cid, "confidence": conf})

    if scored:
        cid, vote_score = scored.most_common(1)[0]
        selected = by_id[cid]
    else:
        selected = max(candidates, key=lambda x: (x.get(rule_key, -9999), x.get("num_files_dominant", x.get("num_files", 0)))) if candidates else None
        vote_score = 0
        cid = selected.get("candidate_id") if selected else None

    decision = {
        "phase": phase,
        "candidate_id": cid,
        "vote_score": vote_score,
        "vote_details": details,
        "rule_score": selected.get(rule_key) if selected else None,
    }
    return selected, decision


def _best_explicit_phase_candidate(candidates: List[Dict], phase: str) -> Optional[Dict]:
    wanted = "arterial" if phase == "arterial" else "venous"
    rule_key = "rule_score_arterial" if phase == "arterial" else "rule_score_venous"
    explicit = [c for c in candidates if c.get("explicit_phase_hint") == wanted]
    if not explicit:
        return None
    return max(explicit, key=lambda x: (x.get(rule_key, -9999), x.get("num_files_dominant", x.get("num_files", 0))))


def _apply_explicit_phase_guard(selected: Optional[Dict], candidates: List[Dict], phase: str, decision: Dict) -> Optional[Dict]:
    if selected is None:
        return selected
    wanted = "arterial" if phase == "arterial" else "venous"
    opposite = "venous" if wanted == "arterial" else "arterial"
    explicit_best = _best_explicit_phase_candidate(candidates, phase)
    selected_hint = selected.get("explicit_phase_hint") or ""
    if explicit_best and selected_hint != wanted:
        decision["overridden_by_explicit_phase_hint"] = True
        decision["previous_candidate_id"] = selected.get("candidate_id")
        decision["candidate_id"] = explicit_best.get("candidate_id")
        decision["explicit_phase_hint"] = wanted
        return explicit_best
    if selected_hint == opposite:
        alternatives = [c for c in candidates if c.get("explicit_phase_hint") != opposite]
        if alternatives:
            rule_key = "rule_score_arterial" if phase == "arterial" else "rule_score_venous"
            fixed = max(alternatives, key=lambda x: (x.get(rule_key, -9999), x.get("num_files_dominant", x.get("num_files", 0))))
            decision["overridden_to_avoid_opposite_phase_hint"] = True
            decision["previous_candidate_id"] = selected.get("candidate_id")
            decision["candidate_id"] = fixed.get("candidate_id")
            return fixed
    return selected


def select_series_with_llm(
    series_list: List[Dict],
    models: Sequence[str],
    base_url: str,
    api_key: str,
    timeout: int,
    thin_slice_max_mm: float,
    max_candidates: int,
) -> Tuple[Dict, Dict, Dict]:
    candidates = filter_candidates(series_list, thin_slice_max_mm, max_candidates=max_candidates)
    if not candidates:
        raise RuntimeError("未找到可供选择的 CT 序列候选。")
    votes = call_llm_ensemble(candidates, models, base_url, api_key, timeout, thin_slice_max_mm)
    selected_a, decision_a = _choose_from_votes(candidates, votes, "arterial")
    selected_v, decision_v = _choose_from_votes(candidates, votes, "venous")
    selected_a = _apply_explicit_phase_guard(selected_a, candidates, "arterial", decision_a)
    selected_v = _apply_explicit_phase_guard(selected_v, candidates, "venous", decision_v)

    if selected_a is None or selected_v is None:
        raise RuntimeError("未能选出动脉期或门脉期序列。")
    if selected_a.get("series_instance_uid") == selected_v.get("series_instance_uid"):
        # If the ensemble collapsed to one series, force venous to the best
        # different rule-based candidate.
        alternatives = [c for c in candidates if c.get("series_instance_uid") != selected_a.get("series_instance_uid")]
        if alternatives:
            selected_v = max(alternatives, key=lambda x: (x.get("rule_score_venous", -9999), x.get("num_files_dominant", x.get("num_files", 0))))
            decision_v["candidate_id"] = selected_v.get("candidate_id")
            decision_v["forced_different_from_arterial"] = True

    debug = {
        "thin_slice_max_mm": thin_slice_max_mm,
        "models": list(models),
        "candidates": [_candidate_public(x) for x in candidates],
        "llm_votes": votes,
        "arterial_decision": decision_a,
        "venous_decision": decision_v,
    }
    return selected_a, selected_v, debug


def process_case_dicom_llm(
    case_root_dir: str,
    image_output_root: str,
    meta_output_root: str,
    debug_output_root: str,
    models: Sequence[str],
    base_url: str,
    api_key: str,
    timeout: int,
    thin_slice_max_mm: float,
    max_candidates: int,
) -> Tuple[str, str, str, Dict]:
    series_list = scan_series(case_root_dir)
    patient_id = extract_patient_id_from_series_list(
        series_list, fallback=os.path.basename(os.path.normpath(case_root_dir)))
    selected_a, selected_v, debug = select_series_with_llm(
        series_list=series_list,
        models=models,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        thin_slice_max_mm=thin_slice_max_mm,
        max_candidates=max_candidates,
    )

    image_case_dir = Path(image_output_root) / patient_id
    image_case_dir.mkdir(parents=True, exist_ok=True)
    image_a_path = str(image_case_dir / "Image_A.nii.gz")
    image_v_path = str(image_case_dir / "Image_V.nii.gz")

    convert_series_to_nifti_from_files(selected_a["files"], image_a_path)
    convert_series_to_nifti_from_files(selected_v["files"], image_v_path)

    case_meta = build_case_meta(patient_id, case_root_dir, selected_a, selected_v)
    case_meta["dicom_selection_method"] = "llm_ensemble_plus_rules"
    case_meta["dicom_selection_models"] = list(models)

    meta_path = Path(meta_output_root) / patient_id / "dicom_meta.json"
    save_json(case_meta, str(meta_path))

    debug_path = Path(debug_output_root) / patient_id / "dicom_llm_selection_debug.json"
    debug["patient_id"] = patient_id
    debug["case_root_dir"] = case_root_dir
    debug["selected_arterial"] = _candidate_public(selected_a)
    debug["selected_venous"] = _candidate_public(selected_v)
    debug["all_series"] = [_candidate_public({**s, "candidate_id": ""}) for s in series_list]
    save_json(debug, str(debug_path))

    print("=" * 100)
    print(f"PatientID: {patient_id}")
    print(f"Selected A: {selected_a.get('candidate_id')} SeriesNumber={selected_a.get('series_number')} desc={selected_a.get('series_description')} dir={selected_a.get('series_dir')}")
    print(f"Selected V: {selected_v.get('candidate_id')} SeriesNumber={selected_v.get('series_number')} desc={selected_v.get('series_description')} dir={selected_v.get('series_dir')}")
    print(f"Image_A: {image_a_path}")
    print(f"Image_V: {image_v_path}")
    print(f"Meta: {meta_path}")
    print(f"Debug: {debug_path}")
    print("=" * 100)
    return patient_id, image_a_path, image_v_path, case_meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM ensemble DICOM series selection and conversion to Image_A/Image_V.")
    p.add_argument("--case-root", required=True, help="One patient DICOM root. Read-only.")
    p.add_argument("--base-dir", required=True, help="Output data root containing Image/Meta/Debug.")
    p.add_argument("--models", default=",".join(DEFAULT_MODELS))
    p.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--llm-api-key", default=os.environ.get("LLM_API_KEY", DEFAULT_API_KEY))
    p.add_argument("--llm-timeout", type=int, default=int(os.environ.get("LLM_TIMEOUT_SEC", "90")))
    p.add_argument("--thin-slice-max-mm", type=float, default=float(os.environ.get("DICOM_THIN_SLICE_MAX_MM", "2.0")))
    p.add_argument("--max-candidates", type=int, default=int(os.environ.get("DICOM_LLM_MAX_CANDIDATES", "24")))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    process_case_dicom_llm(
        case_root_dir=args.case_root,
        image_output_root=str(base_dir / "Image"),
        meta_output_root=str(base_dir / "Meta"),
        debug_output_root=str(base_dir / "Debug"),
        models=models,
        base_url=args.llm_base_url,
        api_key=args.llm_api_key,
        timeout=args.llm_timeout,
        thin_slice_max_mm=args.thin_slice_max_mm,
        max_candidates=args.max_candidates,
    )


if __name__ == "__main__":
    main()
