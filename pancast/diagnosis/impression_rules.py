VESSEL_NAME_MAP = {
    "SMA": "肠系膜上动脉",
    "CA": "腹腔干",
    "CHA": "肝总动脉",
    "SA": "脾动脉",
    "PV": "门静脉",
    "SMV": "肠系膜上静脉",
    "SV": "脾静脉",
    "Confluence": "门静脉-肠系膜上静脉汇合处",
}


def judge_primary_diagnosis(info):
    if not info.get("lesion_present"):
        return "未见明确胰腺占位"

    density = info.get("density")
    enhancement = info.get("enhancement_pattern") or ""
    location = info.get("location_text") or "胰腺"

    # 第一版先做保守规则
    if density == "低密度":
        if ("延迟" in enhancement) or ("轻度" in enhancement) or ("低强化" in enhancement):
            return f"{location}胰腺导管腺癌"
        return f"{location}恶性肿瘤"

    return f"{location}占位性病变，倾向恶性"


def judge_stage_flags(info):
    metastatic = any([
        info.get("liver_metastasis"),
        info.get("lymph_node_metastasis"),
        info.get("ascites"),
        info.get("adrenal_invasion"),
    ])

    locally_advanced = False
    if len(info.get("arterial_involvement", [])) > 0:
        locally_advanced = True

    return {
        "metastatic": metastatic,
        "locally_advanced": locally_advanced,
        "advanced": metastatic or locally_advanced,
    }


def collect_vessel_summary(info):
    names = []

    for item in info.get("arterial_involvement", []):
        vessel_name = VESSEL_NAME_MAP.get(item["name"], item["name"])
        names.append(vessel_name)

    for item in info.get("venous_involvement", []):
        vessel_name = VESSEL_NAME_MAP.get(item["name"], item["name"])
        names.append(vessel_name)

    # 去重但保持顺序
    seen = set()
    deduped = []
    for x in names:
        if x not in seen:
            deduped.append(x)
            seen.add(x)

    return deduped


def build_metastasis_summary(info):
    parts = []

    if info.get("liver_metastasis"):
        parts.append("肝内转移")

    if info.get("lymph_node_metastasis"):
        parts.append("转移性淋巴结显示")

    if info.get("ascites"):
        parts.append("腹腔少量积液")

    if info.get("adrenal_invasion"):
        parts.append("左侧肾上腺受累")

    return parts


def build_incidental_summary(info):
    parts = []

    if info.get("kidney_stone"):
        parts.append("右肾结石")

    if info.get("kidney_cyst"):
        parts.append("左肾囊肿")

    return parts