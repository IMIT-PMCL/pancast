import numpy as np
from scipy import ndimage
from utils.image_utils import masked_mean, masked_mean_excluding

DENSITY_DELTA = 15.0
LOW_ENHANCE_STRONG = 10.0
LOW_ENHANCE_WEAK = 6.0
DELTA_PROGRESSIVE = 8.0
DELTA_MIN_VISIBLE = 5.0
DELTA_NO_ENHANCE = 4.0
ROI_MARGIN = 6


def _to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


def _get_union_bbox(mask1, mask2=None, margin=ROI_MARGIN):
    m1 = _to_binary(mask1)
    if mask2 is None:
        union = m1 > 0
    else:
        m2 = _to_binary(mask2)
        union = (m1 > 0) | (m2 > 0)

    coords = np.argwhere(union)
    if len(coords) == 0:
        return None

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    shape = np.array(mask1.shape)

    mins = np.maximum(mins - margin, 0)
    maxs = np.minimum(maxs + margin, shape)

    return tuple(slice(int(mins[i]), int(maxs[i])) for i in range(3))


def _crop(arr, bbox):
    if bbox is None:
        return arr
    return arr[bbox]


def _make_core(mask_arr, iterations=2):
    m = _to_binary(mask_arr)
    if m.sum() == 0:
        return m
    core = ndimage.binary_erosion(m, iterations=iterations)
    if core.sum() == 0:
        core = m
    return core.astype(np.uint8)


def _make_inner_ring(mask_arr, iterations=2):
    m = _to_binary(mask_arr)
    core = _make_core(mask_arr, iterations=iterations)
    inner = np.logical_and(m > 0, core == 0)
    if inner.sum() == 0:
        return m.astype(np.uint8)
    return inner.astype(np.uint8)


def _masked_std(image_arr, mask_arr):
    mask = mask_arr > 0
    if mask.sum() == 0:
        return None
    vals = image_arr[mask]
    if vals.size == 0:
        return None
    return float(np.std(vals))


def _masked_cv(image_arr, mask_arr):
    mask = mask_arr > 0
    if mask.sum() == 0:
        return None
    vals = image_arr[mask]
    if vals.size == 0:
        return None
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals))
    if abs(mean_v) < 1e-6:
        return None
    return float(std_v / (abs(mean_v) + 1e-6))


def _set_unknown_reason(result, reason):
    reasons = result.setdefault("unknown_reasons", [])
    if reason and reason not in reasons:
        reasons.append(reason)


def _classify_density(tA, pA, tV, pV):
    if tA is not None and pA is not None:
        diff = tA - pA
    elif tV is not None and pV is not None:
        diff = tV - pV
    else:
        return "未知"

    if diff <= -DENSITY_DELTA:
        return "低密度"
    if diff >= DENSITY_DELTA:
        return "高密度"
    return "等密度"


def extract_density_features(case_data):
    result = {
        "tumor_hu_A": None,
        "tumor_hu_V": None,
        "pancreas_hu_A": None,
        "pancreas_hu_V": None,
        "density": "未知",
        "enhancement_pattern": "未知",
        "delta_tumor_AV": None,
        "delta_pancreas_AV": None,
        "tumor_pancreas_diff_A": None,
        "tumor_pancreas_diff_V": None,
        "tumor_std_A": None,
        "tumor_std_V": None,
        "tumor_cv_A": None,
        "tumor_cv_V": None,
        "rim_hu_A": None,
        "core_hu_A": None,
        "rim_hu_V": None,
        "core_hu_V": None,
        "rim_core_diff_A": None,
        "rim_core_diff_V": None,
        "unknown_reasons": []
    }

    image_a = case_data["image_A"]["array"] if case_data["image_A"] is not None else None
    image_v = case_data["image_V"]["array"] if case_data["image_V"] is not None else None

    tumor_a = case_data["masks_A"]["tumor"]["array"] if "tumor" in case_data["masks_A"] else None
    tumor_v = case_data["masks_V"]["tumor"]["array"] if "tumor" in case_data["masks_V"] else None

    pancreas_a = case_data["masks_A"]["pancreas"]["array"] if "pancreas" in case_data["masks_A"] else None
    pancreas_v = case_data["masks_V"]["pancreas"]["array"] if "pancreas" in case_data["masks_V"] else None

    if tumor_a is None or (tumor_a > 0).sum() == 0:
        _set_unknown_reason(result, "tumor_a_missing_or_empty")
    if tumor_v is None or (tumor_v > 0).sum() == 0:
        _set_unknown_reason(result, "tumor_v_missing_or_empty")
    if pancreas_a is None or (pancreas_a > 0).sum() == 0:
        _set_unknown_reason(result, "pancreas_a_missing_or_empty")
    if pancreas_v is None or (pancreas_v > 0).sum() == 0:
        _set_unknown_reason(result, "pancreas_v_missing_or_empty")

    if image_a is not None and tumor_a is not None and (tumor_a > 0).sum() > 0:
        bbox_a = _get_union_bbox(tumor_a, pancreas_a, margin=ROI_MARGIN)
        img_a = _crop(image_a, bbox_a)
        t_a = _crop(tumor_a, bbox_a)
        p_a = _crop(pancreas_a, bbox_a) if pancreas_a is not None else None

        tumor_mean_a = masked_mean(img_a, t_a)
        if tumor_mean_a is not None:
            result["tumor_hu_A"] = round(tumor_mean_a, 2)

        tumor_std_a = _masked_std(img_a, t_a)
        tumor_cv_a = _masked_cv(img_a, t_a)
        if tumor_std_a is not None:
            result["tumor_std_A"] = round(tumor_std_a, 2)
        if tumor_cv_a is not None:
            result["tumor_cv_A"] = round(tumor_cv_a, 4)

        rim_a = _make_inner_ring(t_a, iterations=2)
        core_a = _make_core(t_a, iterations=2)

        rim_mean_a = masked_mean(img_a, rim_a)
        core_mean_a = masked_mean(img_a, core_a)

        if rim_mean_a is not None:
            result["rim_hu_A"] = round(rim_mean_a, 2)
        if core_mean_a is not None:
            result["core_hu_A"] = round(core_mean_a, 2)
        if rim_mean_a is not None and core_mean_a is not None:
            result["rim_core_diff_A"] = round(rim_mean_a - core_mean_a, 2)

        if p_a is not None and (p_a > 0).sum() > 0:
            pancreas_mean_a = masked_mean_excluding(img_a, p_a, t_a)
            if pancreas_mean_a is not None:
                result["pancreas_hu_A"] = round(pancreas_mean_a, 2)

    if image_v is not None and tumor_v is not None and (tumor_v > 0).sum() > 0:
        bbox_v = _get_union_bbox(tumor_v, pancreas_v, margin=ROI_MARGIN)
        img_v = _crop(image_v, bbox_v)
        t_v = _crop(tumor_v, bbox_v)
        p_v = _crop(pancreas_v, bbox_v) if pancreas_v is not None else None

        tumor_mean_v = masked_mean(img_v, t_v)
        if tumor_mean_v is not None:
            result["tumor_hu_V"] = round(tumor_mean_v, 2)

        tumor_std_v = _masked_std(img_v, t_v)
        tumor_cv_v = _masked_cv(img_v, t_v)
        if tumor_std_v is not None:
            result["tumor_std_V"] = round(tumor_std_v, 2)
        if tumor_cv_v is not None:
            result["tumor_cv_V"] = round(tumor_cv_v, 4)

        rim_v = _make_inner_ring(t_v, iterations=2)
        core_v = _make_core(t_v, iterations=2)

        rim_mean_v = masked_mean(img_v, rim_v)
        core_mean_v = masked_mean(img_v, core_v)

        if rim_mean_v is not None:
            result["rim_hu_V"] = round(rim_mean_v, 2)
        if core_mean_v is not None:
            result["core_hu_V"] = round(core_mean_v, 2)
        if rim_mean_v is not None and core_mean_v is not None:
            result["rim_core_diff_V"] = round(rim_mean_v - core_mean_v, 2)

        if p_v is not None and (p_v > 0).sum() > 0:
            pancreas_mean_v = masked_mean_excluding(img_v, p_v, t_v)
            if pancreas_mean_v is not None:
                result["pancreas_hu_V"] = round(pancreas_mean_v, 2)

    tA = result["tumor_hu_A"]
    tV = result["tumor_hu_V"]
    pA = result["pancreas_hu_A"]
    pV = result["pancreas_hu_V"]

    result["density"] = _classify_density(tA, pA, tV, pV)

    if tA is not None and tV is not None:
        result["delta_tumor_AV"] = round(tV - tA, 2)
    if pA is not None and pV is not None:
        result["delta_pancreas_AV"] = round(pV - pA, 2)
    if tA is not None and pA is not None:
        result["tumor_pancreas_diff_A"] = round(pA - tA, 2)
    if tV is not None and pV is not None:
        result["tumor_pancreas_diff_V"] = round(pV - tV, 2)

    diff_A = result["tumor_pancreas_diff_A"]
    diff_V = result["tumor_pancreas_diff_V"]
    delta_tumor = result["delta_tumor_AV"]
    delta_pancreas = result["delta_pancreas_AV"]
    stdA = result["tumor_std_A"]
    stdV = result["tumor_std_V"]
    cvA = result["tumor_cv_A"]
    cvV = result["tumor_cv_V"]
    rim_core_A = result["rim_core_diff_A"]
    rim_core_V = result["rim_core_diff_V"]

    has_a_ref = diff_A is not None
    has_v_ref = diff_V is not None

    if not (has_a_ref or has_v_ref):
        _set_unknown_reason(result, "no_valid_pancreas_reference_for_enhancement")
        return result

    low_enhancement = False
    if diff_A is not None and diff_A >= LOW_ENHANCE_STRONG:
        low_enhancement = True
    if diff_V is not None and diff_V >= LOW_ENHANCE_STRONG:
        low_enhancement = True
    if diff_A is not None and diff_V is not None and diff_A >= LOW_ENHANCE_WEAK and diff_V >= LOW_ENHANCE_WEAK:
        low_enhancement = True

    heterogeneous = False
    if stdA is not None and stdA >= 18:
        heterogeneous = True
    if stdV is not None and stdV >= 18:
        heterogeneous = True
    if cvA is not None and cvA >= 0.18:
        heterogeneous = True
    if cvV is not None and cvV >= 0.18:
        heterogeneous = True

    ring_like = False
    if rim_core_A is not None and rim_core_A >= 10:
        ring_like = True
    if rim_core_V is not None and rim_core_V >= 10:
        ring_like = True

    progressive = False
    if delta_tumor is not None and delta_tumor >= DELTA_PROGRESSIVE:
        progressive = True
    elif delta_tumor is not None and delta_pancreas is not None and (delta_tumor - delta_pancreas) >= DELTA_MIN_VISIBLE:
        progressive = True

    no_obvious_enhancement = False
    if delta_tumor is not None and abs(delta_tumor) <= DELTA_NO_ENHANCE:
        if (diff_A is None or diff_A < LOW_ENHANCE_WEAK) and (diff_V is None or diff_V < LOW_ENHANCE_WEAK):
            no_obvious_enhancement = True

    if low_enhancement:
        if ring_like:
            result["enhancement_pattern"] = "低强化，环形强化"
        elif progressive and heterogeneous:
            result["enhancement_pattern"] = "低强化，不均匀渐进性强化"
        elif progressive:
            result["enhancement_pattern"] = "低强化，渐进性强化"
        elif heterogeneous:
            result["enhancement_pattern"] = "低强化，不均匀强化"
        else:
            result["enhancement_pattern"] = "低强化"
    elif no_obvious_enhancement:
        result["enhancement_pattern"] = "无明显强化"
    else:
        _set_unknown_reason(result, "enhancement_pattern_not_reliably_determined")

    return result
