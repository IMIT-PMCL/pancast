import json
import re
from pathlib import Path
from typing import List, Dict


BASE_DIR = Path(__file__).resolve().parent
GUIDELINE_RULES_PATH = BASE_DIR / "guideline_rules.json"
HISTORICAL_CASES_PATH = BASE_DIR / "historical_cases_example.json"


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def _split_segments(text: str) -> List[str]:
    parts = []
    for line in normalize_text(text).splitlines():
        for seg in re.split(r"[。；;\n]", line):
            seg = seg.strip()
            if seg:
                parts.append(seg)
    return parts


def _is_negative_segment(seg: str) -> bool:
    return any(w in seg for w in ["未见", "无明显", "未显示", "未发现", "不支持"])


def _has_positive_ln(text: str) -> bool:
    for seg in _split_segments(text):
        if _is_negative_segment(seg):
            continue
        if any(k in seg for k in ["肿大淋巴结", "淋巴结转移", "转移性淋巴结"]):
            return True
        if "淋巴结" in seg and any(k in seg for k in ["短径", "长径", "增大", "肿大", "多发", "融合"]):
            return True
    return False


def _has_positive_adrenal_related_finding(text: str) -> bool:
    for seg in _split_segments(text):
        if "肾上腺" not in seg or _is_negative_segment(seg):
            continue
        if any(k in seg for k in ["结节", "增粗", "受累", "侵犯", "累及", "受侵", "浸润", "分界不清", "粘连"]):
            return True
    return False


def load_json(path: Path) -> List[Dict]:
    """
    兼容两类 JSON：
    1. 顶层就是 list
    2. 顶层是 dict，真正内容在 data["rules"]
    """
    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        if "rules" in data and isinstance(data["rules"], list):
            return data["rules"]

    return []


def extract_query_keywords(description_text: str) -> List[str]:
    text = normalize_text(description_text)
    keywords = []

    location_terms = ["胰头", "胰颈", "胰体", "胰尾", "胰体尾"]
    for t in location_terms:
        if t in text:
            keywords.append(t)

    imaging_terms = [
        "低密度", "密度：低", "密度低",
        "等密度", "高密度",
        "轻度延迟渐进性强化", "延迟渐进性强化",
        "不均匀渐进性强化", "低强化", "乏血供", "强化"
    ]
    for t in imaging_terms:
        if t in text:
            keywords.append(t)

    # 这里只加明确出现的血管名字，后面真正 involved 再单独判
    vessel_terms = [
        "肠系膜上动脉", "腹腔干", "肝总动脉", "脾动脉",
        "门静脉", "肠系膜上静脉", "脾静脉",
        "脾血管"
    ]
    for t in vessel_terms:
        if t in text:
            keywords.append(t)

    other_terms = [
        "肝转移", "肝内转移", "转移瘤",
        "肝门区", "腹主动脉旁", "肿大淋巴结", "淋巴结",
        "腹水", "腹腔积液", "少量积液",
        "肾上腺", "左侧肾上腺", "右侧肾上腺",
        "肾结石", "肾囊肿"
    ]
    for t in other_terms:
        if t in text:
            keywords.append(t)

    if "胰腺" in text or "病灶" in text or "占位" in text:
        keywords.append("胰腺占位")

    seen = set()
    result = []
    for k in keywords:
        if k not in seen:
            result.append(k)
            seen.add(k)

    return result


def _positive_segments(text: str) -> List[str]:
    """
    把影像描述拆成小段，便于判断阳性血管关系。
    """
    segments = []
    for line in normalize_text(text).splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.replace("。", "；").split("；") if x.strip()]
        segments.extend(parts)
    return segments


def _vessel_positive(description_text: str, vessel_aliases: List[str]) -> bool:
    """
    只要某个血管所在片段同时出现阳性关系词，且没有（－），才判为 involved
    """
    positive_markers = ["接触", "狭窄", "包绕", "受累", "累及", "侵犯", "管腔狭窄"]
    segments = _positive_segments(description_text)

    for alias in vessel_aliases:
        for seg in segments:
            if alias in seg and any(m in seg for m in positive_markers) and "（－）" not in seg:
                return True
    return False


def infer_query_features(description_text: str) -> Dict:
    text = normalize_text(description_text)

    if "胰体尾" in text:
        location_code = "body_tail"
    elif "胰头" in text:
        location_code = "head"
    elif "胰颈" in text:
        location_code = "neck"
    elif "胰体" in text:
        location_code = "body"
    elif "胰尾" in text:
        location_code = "tail"
    else:
        location_code = "unknown"

    if any(x in text for x in ["低密度", "密度：低", "密度低"]):
        density_type = "low"
    elif "等密度" in text:
        density_type = "iso"
    elif "高密度" in text:
        density_type = "high"
    else:
        density_type = "unknown"

    if any(x in text for x in ["低强化", "乏血供", "轻度延迟渐进性强化", "延迟渐进性强化", "不均匀渐进性强化"]):
        enhancement_type = "pdac_like"
    elif "强化" in text:
        enhancement_type = "enhanced"
    else:
        enhancement_type = "unknown"

    artery_involved = []
    vein_involved = []

    if _vessel_positive(text, ["脾动脉"]):
        artery_involved.append("SA")
    if _vessel_positive(text, ["SMA", "肠系膜上动脉"]):
        artery_involved.append("SMA")
    if _vessel_positive(text, ["CA", "腹腔干"]):
        artery_involved.append("CA")
    if _vessel_positive(text, ["CHA", "肝总动脉"]):
        artery_involved.append("CHA")

    if _vessel_positive(text, ["脾静脉"]):
        vein_involved.append("SV")
    if _vessel_positive(text, ["PV", "门静脉"]):
        vein_involved.append("PV")
    if _vessel_positive(text, ["SMV", "肠系膜上静脉"]):
        vein_involved.append("SMV")
    if _vessel_positive(text, ["门静脉-肠系膜上静脉汇合处"]):
        vein_involved.append("Confluence")

    has_liver_met = any(x in text for x in ["肝转移", "肝内转移", "转移瘤"])
    has_ln = _has_positive_ln(text)
    has_ascites = any(x in text for x in ["腹水", "腹腔积液", "少量积液"])
    has_adrenal_related_finding = _has_positive_adrenal_related_finding(text)

    return {
        "location_code": location_code,
        "density_type": density_type,
        "enhancement_type": enhancement_type,
        "artery_involved": artery_involved,
        "vein_involved": vein_involved,
        "has_liver_met": has_liver_met,
        "has_ln": has_ln,
        "has_ascites": has_ascites,
        "has_adrenal_related_finding": has_adrenal_related_finding,
    }


def score_item_by_keywords(
    query_keywords: List[str],
    item_keywords: List[str],
    item_text: str = ""
) -> int:
    score = 0
    item_keywords = item_keywords or []
    item_text = normalize_text(item_text)

    for q in query_keywords:
        if q in item_keywords:
            score += 3
        elif q and q in item_text:
            score += 1

    return score


def build_guideline_item_text(item: Dict) -> str:
    topic = normalize_text(item.get("topic", ""))
    guidance = normalize_text(item.get("guidance", ""))
    wording = normalize_text(item.get("wording", ""))
    category = normalize_text(item.get("category", ""))

    source_ids = item.get("source_ids", [])
    source_text = " ".join([normalize_text(x) for x in source_ids if x])

    keywords = item.get("keywords", [])
    keyword_text = " ".join([normalize_text(x) for x in keywords if x])

    return " ".join([
        topic,
        guidance,
        wording,
        category,
        source_text,
        keyword_text
    ]).strip()


def retrieve_guidelines(description_text: str, top_k: int = 3) -> List[Dict]:
    kb = load_json(GUIDELINE_RULES_PATH)
    query_keywords = extract_query_keywords(description_text)

    scored = []
    for item in kb:
        if not isinstance(item, dict):
            continue

        item_text = build_guideline_item_text(item)
        score = score_item_by_keywords(
            query_keywords=query_keywords,
            item_keywords=item.get("keywords", []),
            item_text=item_text
        )

        category = item.get("category", "")
        if category in ["diagnostic_pattern", "vascular_summary", "wording_constraint", "metastatic_pattern"]:
            score += 1

        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:top_k]]


def build_historical_case_text(item: Dict) -> str:
    return " ".join([
        normalize_text(item.get("description_text", "")),
        normalize_text(item.get("diagnosis_text", "")),
        " ".join(item.get("tags", []))
    ]).strip()


def score_historical_case(query_features: Dict, item: Dict, base_score: int) -> int:
    score = base_score

    if item.get("quality_level", "") == "high":
        score += 2

    if item.get("location_code", "") == query_features["location_code"] and query_features["location_code"] != "unknown":
        score += 4

    if item.get("density_type", "") == query_features["density_type"] and query_features["density_type"] != "unknown":
        score += 2

    if item.get("enhancement_type", "") == query_features["enhancement_type"] and query_features["enhancement_type"] != "unknown":
        score += 3

    item_arteries = set(item.get("artery_involved", []))
    query_arteries = set(query_features["artery_involved"])
    score += 2 * len(item_arteries & query_arteries)

    item_veins = set(item.get("vein_involved", []))
    query_veins = set(query_features["vein_involved"])
    score += 2 * len(item_veins & query_veins)

    if item.get("has_liver_met", False) == query_features["has_liver_met"]:
        score += 1
    if item.get("has_ln", False) == query_features["has_ln"]:
        score += 1
    if item.get("has_ascites", False) == query_features["has_ascites"]:
        score += 1
    if item.get("has_adrenal_related_finding", False) == query_features["has_adrenal_related_finding"]:
        score += 1

    return score


def retrieve_report_examples(description_text: str, top_k: int = 3) -> List[Dict]:
    kb = load_json(HISTORICAL_CASES_PATH)
    query_keywords = extract_query_keywords(description_text)
    query_features = infer_query_features(description_text)

    # 先按部位筛一版
    same_location_kb = [
        item for item in kb
        if isinstance(item, dict)
        and item.get("location_code", "") == query_features["location_code"]
        and query_features["location_code"] != "unknown"
    ]

    # 如果同部位病例足够，就优先只在同部位里检索
    # 否则回退到全库
    candidate_kb = same_location_kb if len(same_location_kb) >= top_k else kb

    scored = []
    for item in candidate_kb:
        if not isinstance(item, dict):
            continue

        item_text = build_historical_case_text(item)

        base_score = score_item_by_keywords(
            query_keywords=query_keywords,
            item_keywords=item.get("tags", []),
            item_text=item_text
        )

        score = score_historical_case(
            query_features=query_features,
            item=item,
            base_score=base_score
        )

        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:top_k]]


def retrieve_all(description_text: str, guideline_top_k: int = 3, example_top_k: int = 3) -> Dict:
    guideline_hits = retrieve_guidelines(description_text, top_k=guideline_top_k)
    example_hits = retrieve_report_examples(description_text, top_k=example_top_k)

    return {
        "query_keywords": extract_query_keywords(description_text),
        "query_features": infer_query_features(description_text),
        "guideline_hits": guideline_hits,
        "example_hits": example_hits,
    }


if __name__ == "__main__":
    demo_text = """
    1. 病灶
    病灶：实性；密度：低；大小：2.8*2.5cm；边界欠清；部位：胰尾。病灶增强扫描呈低强化，不均匀渐进性强化。
    2. 动脉
    SMA：（－）；腹腔干：（－）；CHA：（－）；脾动脉：与病灶接触，管腔未见明确狭窄。
    3. 静脉
    PV：（－）；SMV：（－）；脾静脉：与病灶接触，管腔轻度狭窄；门静脉-肠系膜上静脉汇合处：（－）。
    4. 邻近器官
    十二指肠未见明显异常；邻近胃；肝脏未见明显异常；脾脏未见明显异常；胆囊未见明显异常。
    """

    result = retrieve_all(demo_text, guideline_top_k=3, example_top_k=3)

    print("===== query_keywords =====")
    print(result["query_keywords"])

    print("\n===== query_features =====")
    print(result["query_features"])

    print("\n===== guideline_hits =====")
    for x in result["guideline_hits"]:
        print(x)

    print("\n===== example_hits =====")
    for x in result["example_hits"]:
        print(x)