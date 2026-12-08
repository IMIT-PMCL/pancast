
import numpy as np
from scipy import ndimage

ROI_MARGIN = 12


def _to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


def _get_coords(mask_arr):
    coords = np.argwhere(mask_arr > 0)  # z, y, x
    if len(coords) == 0:
        return None
    return coords


def _pca_long_axis(coords):
    coords = coords.astype(np.float64)
    center = coords.mean(axis=0, keepdims=True)
    x = coords - center
    cov = np.cov(x.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]
    return center[0], axis


def _project_to_axis(coords, center, axis):
    x = coords - center
    proj = x @ axis
    return proj


def _get_union_bbox(mask1, mask2, margin=ROI_MARGIN):
    m1 = _to_binary(mask1)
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


def _min_distance_mm(mask1, mask2, spacing_xyz):
    m1 = _to_binary(mask1)
    m2 = _to_binary(mask2)

    if m1.sum() == 0 or m2.sum() == 0:
        return None

    bbox = _get_union_bbox(m1, m2, margin=ROI_MARGIN)
    m1c = _crop(m1, bbox)
    m2c = _crop(m2, bbox)

    sampling = [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]]
    dt = ndimage.distance_transform_edt(1 - m2c, sampling=sampling)
    d = dt[m1c > 0].min()
    return float(d)


def _base_location_from_projection(pancreas_mask, tumor_mask):
    result = {
        "base_location_code": "unknown",
        "base_location_text": "未知",
        "tumor_axis_range_norm": None
    }

    pancreas_coords = _get_coords(pancreas_mask)
    tumor_coords = _get_coords(tumor_mask)

    if pancreas_coords is None or tumor_coords is None:
        return result

    center, axis = _pca_long_axis(pancreas_coords)

    pancreas_proj = _project_to_axis(pancreas_coords, center, axis)
    tumor_proj = _project_to_axis(tumor_coords, center, axis)

    pmin, pmax = pancreas_proj.min(), pancreas_proj.max()
    tmin, tmax = tumor_proj.min(), tumor_proj.max()

    if pmax - pmin < 1e-6:
        return result

    tmin_n = (tmin - pmin) / (pmax - pmin)
    tmax_n = (tmax - pmin) / (pmax - pmin)
    tcenter_n = (tmin_n + tmax_n) / 2.0

    if tmax_n <= 0.35:
        code = "head"
        text = "胰头"
    elif tmin_n >= 0.65:
        code = "tail"
        text = "胰尾"
    elif tmin_n >= 0.35 and tmax_n <= 0.65:
        code = "body"
        text = "胰体"
    elif tmin_n >= 0.35 and tmin_n < 0.65 and tmax_n > 0.65:
        code = "body_tail"
        text = "胰体尾部"
    elif tmin_n < 0.35 and tmax_n > 0.35 and tmax_n <= 0.65:
        code = "head_body"
        text = "胰头体部"
    elif tmin_n < 0.35 and tmax_n > 0.65:
        code = "diffuse"
        text = "未知"
    else:
        if tcenter_n < 0.35:
            code = "head"
            text = "胰头"
        elif tcenter_n > 0.65:
            code = "tail"
            text = "胰尾"
        else:
            code = "body"
            text = "胰体"

    result["base_location_code"] = code
    result["base_location_text"] = text
    result["tumor_axis_range_norm"] = [round(float(tmin_n), 3), round(float(tmax_n), 3)]
    return result


def extract_location_features(case_data):
    result = {
        "base_location_code": "unknown",
        "base_location_text": "未知",
        "location_code": "unknown",
        "location_text": "未知",
        "tumor_axis_range_norm": None,
        "location_reason": []
    }

    if "pancreas" not in case_data["masks_A"] or "tumor" not in case_data["masks_A"]:
        return result

    pancreas = case_data["masks_A"]["pancreas"]["array"]
    tumor_a = case_data["masks_A"]["tumor"]["array"]
    spacing_a = case_data["image_A"]["spacing"]

    base_info = _base_location_from_projection(pancreas, tumor_a)
    result.update(base_info)

    base_code = base_info["base_location_code"]
    final_code = base_code
    reasons = []

    sa_d = None
    if "SA" in case_data["arteries"]:
        sa_d = _min_distance_mm(tumor_a, case_data["arteries"]["SA"]["array"], spacing_a)

    tumor_v = case_data["masks_V"]["tumor"]["array"] if "tumor" in case_data["masks_V"] else None
    spacing_v = case_data["image_V"]["spacing"] if case_data["image_V"] is not None else None

    sv_d = pv_d = smv_d = con_d = None
    if tumor_v is not None and spacing_v is not None:
        if "SV" in case_data["veins"]:
            sv_d = _min_distance_mm(tumor_v, case_data["veins"]["SV"]["array"], spacing_v)
        if "PV" in case_data["veins"]:
            pv_d = _min_distance_mm(tumor_v, case_data["veins"]["PV"]["array"], spacing_v)
        if "SMV" in case_data["veins"]:
            smv_d = _min_distance_mm(tumor_v, case_data["veins"]["SMV"]["array"], spacing_v)
        if "Confluence" in case_data["veins"]:
            con_d = _min_distance_mm(tumor_v, case_data["veins"]["Confluence"]["array"], spacing_v)

    duo_d = gb_d = sto_d = spl_d = None
    if "duodenum" in case_data["masks_A"]:
        duo_d = _min_distance_mm(tumor_a, case_data["masks_A"]["duodenum"]["array"], spacing_a)
    if "gallbladder" in case_data["masks_A"]:
        gb_d = _min_distance_mm(tumor_a, case_data["masks_A"]["gallbladder"]["array"], spacing_a)
    if "stomach" in case_data["masks_A"]:
        sto_d = _min_distance_mm(tumor_a, case_data["masks_A"]["stomach"]["array"], spacing_a)
    if "spleen" in case_data["masks_A"]:
        spl_d = _min_distance_mm(tumor_a, case_data["masks_A"]["spleen"]["array"], spacing_a)

    head_score = 0
    tail_score = 0

    if duo_d is not None and duo_d <= 5:
        head_score += 2
        reasons.append(f"十二指肠近({duo_d:.2f}mm)")
    if gb_d is not None and gb_d <= 20:
        head_score += 1
        reasons.append(f"胆囊较近({gb_d:.2f}mm)")
    if pv_d is not None and pv_d <= 5:
        head_score += 2
        reasons.append(f"PV近({pv_d:.2f}mm)")
    if smv_d is not None and smv_d <= 5:
        head_score += 2
        reasons.append(f"SMV近({smv_d:.2f}mm)")
    if con_d is not None and con_d <= 5:
        head_score += 2
        reasons.append(f"Confluence近({con_d:.2f}mm)")

    if sa_d is not None and sa_d <= 3:
        tail_score += 2
        reasons.append(f"SA近({sa_d:.2f}mm)")
    if sv_d is not None and sv_d <= 3:
        tail_score += 2
        reasons.append(f"SV近({sv_d:.2f}mm)")
    if sto_d is not None and sto_d <= 5:
        tail_score += 1
        reasons.append(f"胃近({sto_d:.2f}mm)")
    if spl_d is not None and spl_d <= 10:
        tail_score += 1
        reasons.append(f"脾近({spl_d:.2f}mm)")

    if tail_score >= head_score + 2:
        if base_code in ["tail", "body_tail"]:
            final_code = base_code
        elif base_code == "body":
            final_code = "body_tail"
        else:
            final_code = "tail"
    elif head_score >= tail_score + 2:
        if base_code in ["head", "head_body"]:
            final_code = "head"
        else:
            final_code = "head"
    else:
        final_code = base_code

    # diffuse is an extent pattern, not a usable anatomic location in the report.
    # Use clear head/tail landmark evidence if available; otherwise suppress location.
    if final_code == "diffuse":
        if head_score > tail_score:
            final_code = "head"
            reasons.append("diffuse projection corrected to head by adjacent landmarks")
        elif tail_score > head_score:
            final_code = "tail"
            reasons.append("diffuse projection corrected to tail by adjacent landmarks")
        else:
            final_code = "unknown"
            reasons.append("diffuse projection suppressed as location")

    code_to_text = {
        "head": "胰头部",
        "uncinate": "钩突部",
        "head_uncinate": "胰头钩突部",
        "neck": "胰颈部",
        "body": "胰体部",
        "tail": "胰尾部",
        "body_tail": "胰体尾部",
        "head_body": "胰头体部",
        "diffuse": "未知",
        "unknown": "未知"
    }

    result["location_code"] = final_code
    result["location_text"] = code_to_text.get(final_code, "未知")
    result["location_reason"] = reasons

    return result
