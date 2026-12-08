MILD_STENOSIS_TH = 0.40
STENOSIS_TH = 0.70
OCCLUSION_TH = 0.95
# Distance-only or tiny-angle findings are not reported as suspicious contact.
REPORT_DISTANCE_ONLY_SUSPICIOUS_CONTACT = False
DISTANCE_ONLY_SUSPICIOUS_CONTACT_MM = 1.0


def _map_lumen_status(stenosis_ratio, stenosis_grade):
    if stenosis_grade == "闭塞":
        return "管腔闭塞"

    if stenosis_ratio is not None:
        if stenosis_ratio >= OCCLUSION_TH:
            return "管腔闭塞"
        elif stenosis_ratio >= STENOSIS_TH:
            return "管腔狭窄"
        elif stenosis_ratio >= MILD_STENOSIS_TH:
            return "管腔轻度狭窄"
        else:
            return "管腔未见明确狭窄"

    if stenosis_grade == "轻度狭窄":
        return "管腔轻度狭窄"
    if stenosis_grade == "狭窄":
        return "管腔狭窄"
    if stenosis_grade == "无明显狭窄":
        return "管腔未见明确狭窄"

    return None


def _map_encasement_extent(angle_deg):
    if angle_deg is None:
        return None
    if angle_deg >= 330:
        return '1周'
    if angle_deg >= 180:
        return '管径＞1/2周'
    return '管径≤1/2周'


def _artery_main_relation(distance_mm, contact, angle_deg, lumen_status):
    if distance_mm is None or contact is None:
        return '（－）'

    if not contact:
        return '（－）'

    if angle_deg is not None and angle_deg >= 180:
        return '包绕'

    if lumen_status == '管腔闭塞':
        return '侵犯'

    return '接触'


def _vein_main_relation(distance_mm, contact, angle_deg, lumen_status):
    if distance_mm is None or contact is None:
        return '（－）'

    if not contact:
        return '（－）'

    if angle_deg is not None and angle_deg >= 180:
        return '包绕'

    if lumen_status == '管腔闭塞':
        return '闭塞'

    if lumen_status == '管腔狭窄':
        return '狭窄'

    return '接触'


def _build_single_result(distance_mm, contact, angle_deg, contact_ratio_max,
                         stenosis_ratio, stenosis_grade, vessel_type):
    lumen_status = _map_lumen_status(stenosis_ratio, stenosis_grade)

    if vessel_type == "artery":
        main_relation = _artery_main_relation(distance_mm, contact, angle_deg, lumen_status)
    else:
        main_relation = _vein_main_relation(distance_mm, contact, angle_deg, lumen_status)

    if contact and main_relation != '（－）':
        encasement_extent = _map_encasement_extent(angle_deg)
    else:
        encasement_extent = None

    return {
        "min_distance_mm": distance_mm,
        "contact": contact,
        "contact_angle_deg": angle_deg,
        "contact_ratio": contact_ratio_max,
        "stenosis_ratio": stenosis_ratio,
        "stenosis_grade": stenosis_grade,
        "main_relation": main_relation,
        "lumen_status": lumen_status,
        "encasement_extent": encasement_extent,
        "status": main_relation,
        "relation": main_relation,
    }


def merge_vessel_rule_features(vessel_features, angle_features, stenosis_features):
    result = {
        "artery": {},
        "vein": {}
    }

    for vessel_name in ["SMA", "CA", "CHA", "SA"]:
        base = vessel_features["artery"].get(vessel_name, {})
        ang = angle_features["artery"].get(vessel_name, {})
        sten = stenosis_features["artery"].get(vessel_name, {})

        result["artery"][vessel_name] = _build_single_result(
            distance_mm=base.get("min_distance_mm"),
            contact=base.get("contact"),
            angle_deg=ang.get("max_contact_angle_deg"),
            contact_ratio_max=ang.get("contact_ratio_max"),
            stenosis_ratio=sten.get("stenosis_ratio"),
            stenosis_grade=sten.get("stenosis_grade", "未知"),
            vessel_type="artery"
        )

    for vessel_name in ["PV", "SMV", "SV", "Confluence"]:
        base = vessel_features["vein"].get(vessel_name, {})
        ang = angle_features["vein"].get(vessel_name, {})
        sten = stenosis_features["vein"].get(vessel_name, {})

        result["vein"][vessel_name] = _build_single_result(
            distance_mm=base.get("min_distance_mm"),
            contact=base.get("contact"),
            angle_deg=ang.get("max_contact_angle_deg"),
            contact_ratio_max=ang.get("contact_ratio_max"),
            stenosis_ratio=sten.get("stenosis_ratio"),
            stenosis_grade=sten.get("stenosis_grade", "未知"),
            vessel_type="vein"
        )

    return result
