import os
import numpy as np
from scipy import ndimage


STATION_TEXT_MAP = {
    "periportal": "肝门/肝十二指肠韧带区见可疑肿大淋巴结",
    "celiac_cha": "腹腔干/肝总动脉周围见可疑肿大淋巴结",
    "sma_root": "SMA根部区见可疑肿大淋巴结",
    "paraaortic": "腹主动脉旁见可疑肿大淋巴结",
}

# 这个模块只是基于软组织阈值 + landmark 的 MVP 规则，不是真正的淋巴结分割模型。
# 旧版会把 ROI 内任意软组织小连通域当“可疑淋巴结”，容易导致几乎所有病例阳性。
# 默认关闭阳性输出，只保留调试能力。若确实要测试旧规则，可设置 REPORT_ENABLE_LN_STATION_RULES=1。
ENABLE_LN_STATION_RULES = os.environ.get("REPORT_ENABLE_LN_STATION_RULES", "0").strip() == "1"
MIN_STATION_HIT_COUNT = int(os.environ.get("REPORT_LN_STATION_MIN_HIT_COUNT", "2"))


def _get_arr(item):
    if item is None:
        return None
    arr = item.get("array")
    if arr is None:
        return None
    return (arr > 0).astype(np.uint8)


def _spacing_zyx(case_data):
    img_v = case_data.get("image_V")
    if img_v is None:
        return None
    spacing_xyz = img_v.get("spacing")
    if spacing_xyz is None or len(spacing_xyz) < 3:
        return None
    return float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0])


def _dilate(mask, spacing_zyx, mm):
    if mask is None:
        return None
    sz, sy, sx = spacing_zyx
    rz = max(1, int(round(mm / max(sz, 1e-6))))
    ry = max(1, int(round(mm / max(sy, 1e-6))))
    rx = max(1, int(round(mm / max(sx, 1e-6))))
    structure = np.ones((rz * 2 + 1, ry * 2 + 1, rx * 2 + 1), dtype=bool)
    return ndimage.binary_dilation(mask.astype(bool), structure=structure)


def _safe_or(mask_list):
    valid = [m.astype(bool) for m in mask_list if m is not None]
    if not valid:
        return None
    out = np.zeros_like(valid[0], dtype=bool)
    for m in valid:
        out |= m
    return out


def _bbox(mask):
    if mask is None:
        return None
    pts = np.argwhere(mask > 0)
    if len(pts) == 0:
        return None
    z0, y0, x0 = pts.min(axis=0)
    z1, y1, x1 = pts.max(axis=0)
    return int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)


def _mask_from_case(case_data, group, name):
    return _get_arr(case_data.get(group, {}).get(name))


def _build_exclusion_mask(case_data):
    masks = []

    for group, names in [
        ("masks_V", [
            "duodenum", "gallbladder", "liver", "pancreas", "spleen", "stomach",
            "aorta", "inferior_vena_cava", "portal_vein_and_splenic_vein",
            "kidney_left", "kidney_right", "vertebrae_L1", "vertebrae_L2", "vertebrae_L3",
            "tumor"
        ]),
        ("masks_A", ["tumor"]),
        ("arteries", ["SMA", "CA", "CHA", "SA"]),
        ("veins", ["PV", "SMV", "SV", "Confluence"]),
    ]:
        for name in names:
            masks.append(_mask_from_case(case_data, group, name))

    excl = _safe_or(masks)
    if excl is None:
        img_v = case_data.get("image_V")
        if img_v is None:
            return None
        excl = np.zeros_like(img_v["array"], dtype=bool)
    return excl


def _build_periportal_roi(case_data, spacing_zyx, shape):
    pvsv = _mask_from_case(case_data, "masks_V", "portal_vein_and_splenic_vein")
    liver = _mask_from_case(case_data, "masks_V", "liver")
    pancreas = _mask_from_case(case_data, "masks_V", "pancreas")
    ivc = _mask_from_case(case_data, "masks_V", "inferior_vena_cava")

    if pvsv is None:
        return np.zeros(shape, dtype=bool)

    roi = _dilate(pvsv, spacing_zyx, mm=10.0)

    bbox_pv = _bbox(pvsv)
    bbox_pan = _bbox(pancreas)
    bbox_liver = _bbox(liver)
    if bbox_pv is not None:
        z_low = bbox_pv[0]
        z_high = bbox_pv[1]
        if bbox_pan is not None:
            z_low = max(0, bbox_pan[0] - 20)
        if bbox_liver is not None:
            z_high = min(shape[0] - 1, bbox_liver[1] + 10)
        keep = np.zeros(shape, dtype=bool)
        keep[z_low:z_high + 1, :, :] = True
        roi &= keep

    if ivc is not None:
        pts = np.argwhere(ivc > 0)
        if len(pts) > 0:
            _, y_mean, _ = pts.mean(axis=0)
            keep = np.zeros(shape, dtype=bool)
            keep[:, : int(y_mean) + 80, :] = True
            roi &= keep

    return roi


def _build_celiac_cha_roi(case_data, spacing_zyx, shape):
    ca = _mask_from_case(case_data, "arteries", "CA")
    cha = _mask_from_case(case_data, "arteries", "CHA")
    aorta = _mask_from_case(case_data, "masks_V", "aorta")
    pancreas = _mask_from_case(case_data, "masks_V", "pancreas")

    vessel = _safe_or([ca, cha])
    if vessel is None:
        return np.zeros(shape, dtype=bool)

    roi = _dilate(vessel, spacing_zyx, mm=10.0)

    bbox_pan = _bbox(pancreas)
    if bbox_pan is not None:
        z0, z1 = bbox_pan[0], bbox_pan[1]
        keep = np.zeros(shape, dtype=bool)
        keep[max(0, z0 - 40): min(shape[0], z1 + 30), :, :] = True
        roi &= keep

    if aorta is not None:
        pts = np.argwhere(aorta > 0)
        if len(pts) > 0:
            _, _, x_mean = pts.mean(axis=0)
            keep = np.zeros(shape, dtype=bool)
            keep[:, :, max(0, int(x_mean) - 120): min(shape[2], int(x_mean) + 120)] = True
            roi &= keep

    return roi


def _build_sma_root_roi(case_data, spacing_zyx, shape):
    sma = _mask_from_case(case_data, "arteries", "SMA")
    pancreas = _mask_from_case(case_data, "masks_V", "pancreas")

    if sma is None:
        return np.zeros(shape, dtype=bool)

    roi = _dilate(sma, spacing_zyx, mm=10.0)

    bbox_pan = _bbox(pancreas)
    if bbox_pan is not None:
        z0, z1 = bbox_pan[0], bbox_pan[1]
        keep = np.zeros(shape, dtype=bool)
        keep[max(0, z0 - 20): min(shape[0], z1 + 50), :, :] = True
        roi &= keep

    return roi


def _build_paraaortic_roi(case_data, spacing_zyx, shape):
    aorta = _mask_from_case(case_data, "masks_V", "aorta")
    vertebra = _safe_or([
        _mask_from_case(case_data, "masks_V", "vertebrae_L1"),
        _mask_from_case(case_data, "masks_V", "vertebrae_L2"),
        _mask_from_case(case_data, "masks_V", "vertebrae_L3"),
    ])
    pancreas = _mask_from_case(case_data, "masks_V", "pancreas")

    if aorta is None:
        return np.zeros(shape, dtype=bool)

    outer = _dilate(aorta, spacing_zyx, mm=15.0)
    inner = _dilate(aorta, spacing_zyx, mm=4.0)
    roi = outer & (~inner)

    bbox_pan = _bbox(pancreas)
    if bbox_pan is not None:
        keep = np.zeros(shape, dtype=bool)
        keep[max(0, bbox_pan[0] - 40):, :, :] = True
        roi &= keep

    if vertebra is not None:
        pts = np.argwhere(vertebra > 0)
        if len(pts) > 0:
            _, y_mean, _ = pts.mean(axis=0)
            keep = np.zeros(shape, dtype=bool)
            keep[:, max(0, int(y_mean) - 80): int(y_mean) + 50, :] = True
            roi &= keep

    return roi


def _candidate_components(image_v, search_roi, exclusion, spacing_zyx):
    if search_roi is None:
        return []

    # 软组织强度 MVP：压制脂肪/高密度骨，保留软组织候选
    soft = (image_v >= 20) & (image_v <= 90)
    cand = soft & search_roi & (~exclusion)

    # 小范围开运算去毛刺
    cand = ndimage.binary_opening(cand, structure=np.ones((3, 3, 3), dtype=bool))

    labeled, num = ndimage.label(cand)
    voxel_volume = float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])

    candidates = []
    for idx in range(1, num + 1):
        cc = (labeled == idx)
        voxels = int(cc.sum())
        vol_mm3 = voxels * voxel_volume
        if vol_mm3 < 20 or vol_mm3 > 5000:
            continue
        candidates.append(cc)
    return candidates


def infer_ln_station_by_rules(case_data):
    """
    基于 landmarks 的 MVP 规则版本。
    若 Totalseg landmarks 缺失，会自动退化为无站位结果，不会让主流程报错。
    """
    result = {
        "available": False,
        "stations": [],
        "candidate_count": 0,
        "error": "",
    }

    if not ENABLE_LN_STATION_RULES:
        result["error"] = "规则法淋巴结站位默认关闭：旧版容易产生全病例假阳性；如需测试，设置 REPORT_ENABLE_LN_STATION_RULES=1"
        return result

    try:
        img_v_obj = case_data.get("image_V")
        if img_v_obj is None:
            result["error"] = "缺少 V期影像"
            return result

        image_v = img_v_obj["array"].astype(np.float32)
        shape = image_v.shape
        spacing_zyx = _spacing_zyx(case_data)
        if spacing_zyx is None:
            result["error"] = "缺少 spacing"
            return result

        periportal_roi = _build_periportal_roi(case_data, spacing_zyx, shape)
        celiac_cha_roi = _build_celiac_cha_roi(case_data, spacing_zyx, shape)
        sma_root_roi = _build_sma_root_roi(case_data, spacing_zyx, shape)
        paraaortic_roi = _build_paraaortic_roi(case_data, spacing_zyx, shape)

        search_roi = _safe_or([periportal_roi, celiac_cha_roi, sma_root_roi, paraaortic_roi])
        if search_roi is None or int(search_roi.sum()) == 0:
            result["error"] = "缺少可用站位 ROI（通常意味着 Totalseg landmarks 未生成）"
            return result

        exclusion = _build_exclusion_mask(case_data)
        if exclusion is None:
            exclusion = np.zeros(shape, dtype=bool)

        candidates = _candidate_components(image_v, search_roi, exclusion, spacing_zyx)
        result["candidate_count"] = len(candidates)

        station_hits = {k: 0 for k in STATION_TEXT_MAP}
        roi_map = {
            "periportal": periportal_roi,
            "celiac_cha": celiac_cha_roi,
            "sma_root": sma_root_roi,
            "paraaortic": paraaortic_roi,
        }

        for cc in candidates:
            overlap = {k: int((cc & roi).sum()) for k, roi in roi_map.items()}
            best_station = max(overlap, key=overlap.get)
            if overlap[best_station] > 0:
                station_hits[best_station] += 1

        stations = []
        for key in ["periportal", "celiac_cha", "sma_root", "paraaortic"]:
            if station_hits[key] >= MIN_STATION_HIT_COUNT:
                stations.append({
                    "name": key,
                    "count": int(station_hits[key]),
                    "text": STATION_TEXT_MAP[key],
                })

        result["available"] = True
        result["stations"] = stations
        return result

    except Exception as e:
        result["error"] = str(e)
        return result
