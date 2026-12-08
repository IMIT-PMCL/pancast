import numpy as np

from utils.mask_utils import get_volume_ml
from utils.image_utils import masked_mean


def _largest_coronal_slice(mask_arr):
    """
    在冠状面（固定 y，看 z-x 平面）中找到面积最大的那一层
    mask_arr: z, y, x
    返回:
        best_y, best_slice_2d
    """
    best_y = None
    best_area = -1
    best_slice = None

    for y in range(mask_arr.shape[1]):
        sl = (mask_arr[:, y, :] > 0).astype(np.uint8)  # z, x
        area = int(sl.sum())
        if area > best_area:
            best_area = area
            best_y = y
            best_slice = sl

    return best_y, best_slice


def _bbox_size_on_2d(mask2d, spacing_row_mm, spacing_col_mm):
    """
    在 2D mask 上用 bbox 量长短径
    mask2d: 行列二维数组，这里是 z-x 平面
    spacing_row_mm: 行方向 spacing（这里对应 z）
    spacing_col_mm: 列方向 spacing（这里对应 x）
    """
    coords = np.argwhere(mask2d > 0)
    if len(coords) == 0:
        return None, None

    rmin, cmin = coords.min(axis=0)
    rmax, cmax = coords.max(axis=0)

    row_len_mm = (rmax - rmin + 1) * spacing_row_mm
    col_len_mm = (cmax - cmin + 1) * spacing_col_mm

    long_cm = float(round(max(row_len_mm, col_len_mm) / 10.0, 1))
    short_cm = float(round(min(row_len_mm, col_len_mm) / 10.0, 1))
    return long_cm, short_cm


def _classify_solid_cystic(case_data):
    """
    基于 tumor mask 内体素的低密度/低强化比例，粗分为：
    - 实性
    - 囊实性

    规则说明：
    1. 如果只有 A 期：
       - A 期 HU <= 25 的体素视为疑似囊性成分
    2. 如果同时有 A/V 期：
       - A <= 25，或
       - A <= 35 且 V <= 40 且 (V - A) <= 8
         视为疑似囊性成分
    3. 疑似囊性体素占比 >= 0.12 -> 囊实性
       否则 -> 实性
    """
    if "tumor" not in case_data["masks_A"]:
        return None, None

    if case_data["image_A"] is None:
        return None, None

    tumor_a = case_data["masks_A"]["tumor"]["array"] > 0
    if tumor_a.sum() == 0:
        return None, None

    img_a = case_data["image_A"]["array"]
    vals_a = img_a[tumor_a]
    if vals_a.size == 0:
        return None, None

    use_v = (
        case_data["image_V"] is not None
        and "tumor" in case_data["masks_V"]
    )

    if use_v:
        tumor_v = case_data["masks_V"]["tumor"]["array"] > 0
        img_v = case_data["image_V"]["array"]

        # 只有在 shape 一致时才联合 A/V 判定，否则退回只用 A 期
        if tumor_v.shape == tumor_a.shape and img_v.shape == img_a.shape:
            vals_v = img_v[tumor_v]

            n = min(vals_a.size, vals_v.size)
            if n > 0:
                vals_a_use = vals_a[:n]
                vals_v_use = vals_v[:n]

                cystic_mask = (
                    (vals_a_use <= 25)
                    | (
                        (vals_a_use <= 35)
                        & (vals_v_use <= 40)
                        & ((vals_v_use - vals_a_use) <= 8)
                    )
                )

                cystic_ratio = float(cystic_mask.sum() / n)
                solid_cystic = "囊实性" if cystic_ratio >= 0.12 else "实性"
                return solid_cystic, round(cystic_ratio, 3)

    # 回退：只用 A 期
    cystic_mask = (vals_a <= 25)
    cystic_ratio = float(cystic_mask.sum() / vals_a.size)
    solid_cystic = "囊实性" if cystic_ratio >= 0.12 else "实性"
    return solid_cystic, round(cystic_ratio, 3)


def extract_lesion_features(case_data):
    result = {
        "present": False,
        "volume_ml": None,
        "long_diameter_cm": None,
        "short_diameter_cm": None,
        "hu_mean_A": None,
        "hu_mean_V": None,
        "solid_cystic": None,
        "cystic_ratio": None,
        "size_plane": "coronal_max_slice",
        "best_coronal_y": None
    }

    # Pick the lesion source: prefer the arterial tumor (tumA), but FALL BACK to the venous tumor
    # (tumV) when tumA is missing/empty. Tumor & vessels come from one exclusive multiclass and the
    # arterial tumor label is frequently dropped (split-skip / model collapse); with no fallback the
    # report wrongly says "未见明确占位" even when a clear venous-phase tumor exists.
    has_a = ("tumor" in case_data["masks_A"]
             and case_data["masks_A"]["tumor"] is not None
             and (case_data["masks_A"]["tumor"]["array"] > 0).sum() > 0)
    has_v = ("tumor" in case_data["masks_V"]
             and case_data["masks_V"]["tumor"] is not None
             and (case_data["masks_V"]["tumor"]["array"] > 0).sum() > 0)

    if not has_a and not has_v:
        return result

    if has_a:
        tumor_a = case_data["masks_A"]["tumor"]["array"]
        spacing_a = case_data["masks_A"]["tumor"]["spacing"]  # x, y, z
        result["lesion_phase"] = "A"
    else:
        # venous-only tumor: use tumV geometry for all size/volume measurements
        tumor_a = case_data["masks_V"]["tumor"]["array"]
        spacing_a = case_data["masks_V"]["tumor"]["spacing"]
        result["lesion_phase"] = "V"

    result["present"] = True
    result["volume_ml"] = float(round(get_volume_ml(tumor_a, spacing_a), 2))

    # 实性 / 囊实性 (needs the arterial tumor; skip when only the venous tumor is available)
    if has_a:
        solid_cystic, cystic_ratio = _classify_solid_cystic(case_data)
        result["solid_cystic"] = solid_cystic
        result["cystic_ratio"] = cystic_ratio

    # 冠状面最大层面大小
    best_y, best_slice = _largest_coronal_slice(tumor_a)
    result["best_coronal_y"] = int(best_y) if best_y is not None else None

    if best_slice is not None:
        # 冠状面是 z-x 平面
        # 行方向是 z，对应 spacing_z = spacing_a[2]
        # 列方向是 x，对应 spacing_x = spacing_a[0]
        long_cm, short_cm = _bbox_size_on_2d(
            best_slice,
            spacing_row_mm=spacing_a[2],
            spacing_col_mm=spacing_a[0]
        )
        result["long_diameter_cm"] = float(long_cm) if long_cm is not None else None
        result["short_diameter_cm"] = float(short_cm) if short_cm is not None else None

    # HU — measure each phase against ITS OWN tumor mask (never cross geometries)
    if has_a and case_data["image_A"] is not None:
        mean_a = masked_mean(case_data["image_A"]["array"], case_data["masks_A"]["tumor"]["array"])
        result["hu_mean_A"] = round(float(mean_a), 2) if mean_a is not None else None

    if has_v and case_data["image_V"] is not None:
        mean_v = masked_mean(case_data["image_V"]["array"], case_data["masks_V"]["tumor"]["array"])
        result["hu_mean_V"] = round(float(mean_v), 2) if mean_v is not None else None

    return result