import numpy as np
from scipy import ndimage


ARTERY_VESSELS = ["SMA", "CA", "CHA", "SA"]
VEIN_VESSELS = ["PV", "SMV", "SV", "Confluence"]

ROI_MARGIN = 24

# Tumor and vessels come from a SINGLE mutually-exclusive multiclass segmentation (tumA is label 5 of
# the same volume whose labels 1-4 are the arteries), so tumor-vessel voxel OVERLAP is always empty by
# construction. Contact must therefore be judged by PROXIMITY: tumor within CONTACT_DIST_MM of the
# vessel wall (real abutment/encasement leaves the masks adjacent, ~1 voxel apart, not overlapping).
CONTACT_DIST_MM = 2.0


def _to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


def _get_bbox(mask_arr, margin=20):
    coords = np.argwhere(mask_arr > 0)
    if len(coords) == 0:
        return None

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1

    mins = np.maximum(mins - margin, 0)
    maxs = np.minimum(maxs + margin, np.array(mask_arr.shape))

    return tuple(slice(int(mins[i]), int(maxs[i])) for i in range(3))


def _get_union_bbox(mask1, mask2, margin=20):
    m1 = _to_binary(mask1)
    m2 = _to_binary(mask2)
    union = ((m1 > 0) | (m2 > 0)).astype(np.uint8)
    return _get_bbox(union, margin=margin)


def _crop_with_bbox(arr, bbox):
    if bbox is None:
        return arr
    return arr[bbox]


def min_distance_mm(mask1, mask2, spacing_xyz):
    """
    mask arr: z,y,x
    spacing_xyz: x,y,z
    """
    m1 = _to_binary(mask1)
    m2 = _to_binary(mask2)

    if m1.sum() == 0 or m2.sum() == 0:
        return None

    # 只在联合 ROI 中计算，避免整幅体积 EDT
    bbox = _get_union_bbox(m1, m2, margin=ROI_MARGIN)
    m1 = _crop_with_bbox(m1, bbox)
    m2 = _crop_with_bbox(m2, bbox)

    sampling = [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]]  # z,y,x
    dt = ndimage.distance_transform_edt(1 - m2, sampling=sampling)
    d = dt[m1 > 0].min()
    return float(d)


def is_contact(mask1, mask2, spacing_xyz=None, contact_mm=CONTACT_DIST_MM):
    """Proximity-based contact: True when the two masks are within contact_mm of each other.

    The masks are mutually-exclusive labels of one multiclass volume, so literal voxel overlap
    (the old test) is impossible and always returned False. If spacing is unavailable we fall back
    to voxel-overlap so callers that pass no spacing keep working.
    """
    m1 = _to_binary(mask1)
    m2 = _to_binary(mask2)

    if m1.sum() == 0 or m2.sum() == 0:
        return False

    if spacing_xyz is None:
        bbox = _get_union_bbox(m1, m2, margin=1)
        m1c = _crop_with_bbox(m1, bbox)
        m2c = _crop_with_bbox(m2, bbox)
        return bool(np.logical_and(m1c, m2c).sum() > 0)

    d = min_distance_mm(m1, m2, spacing_xyz)
    return d is not None and d <= contact_mm


def _build_one_vessel_feature(tumor_mask, vessel_mask, spacing_xyz):
    if vessel_mask is None:
        return {
            "min_distance_mm": None,
            "contact": None
        }

    tumor_bin = _to_binary(tumor_mask)
    vessel_bin = _to_binary(vessel_mask)

    if tumor_bin.sum() == 0 or vessel_bin.sum() == 0:
        return {
            "min_distance_mm": None,
            "contact": False
        }

    # 肿瘤与血管为互斥多分类标签，永不重叠 -> 用最近距离判断接触。
    d = min_distance_mm(tumor_bin, vessel_bin, spacing_xyz)
    c = bool(d is not None and d <= CONTACT_DIST_MM)

    return {
        "min_distance_mm": None if d is None else round(d, 2),
        "contact": c
    }


def extract_vessel_features(case_data):
    """
    返回格式：
    {
        "artery": {
            "SMA": {"min_distance_mm": ..., "contact": ...},
            ...
        },
        "vein": {
            "PV": {"min_distance_mm": ..., "contact": ...},
            ...
        }
    }
    """
    result = {
        "artery": {},
        "vein": {}
    }

    # 动脉：用动脉期 tumor_A
    if "tumor" in case_data["masks_A"] and case_data["image_A"] is not None:
        tumor_a = case_data["masks_A"]["tumor"]["array"]
        spacing_a = case_data["image_A"]["spacing"]

        for vessel_name in ARTERY_VESSELS:
            vessel_item = case_data["arteries"].get(vessel_name, None)
            vessel_arr = vessel_item["array"] if vessel_item is not None else None
            result["artery"][vessel_name] = _build_one_vessel_feature(
                tumor_a, vessel_arr, spacing_a
            )
    else:
        for vessel_name in ARTERY_VESSELS:
            result["artery"][vessel_name] = {
                "min_distance_mm": None,
                "contact": None
            }

    # 静脉：用门脉期 tumor_V
    if "tumor" in case_data["masks_V"] and case_data["image_V"] is not None:
        tumor_v = case_data["masks_V"]["tumor"]["array"]
        spacing_v = case_data["image_V"]["spacing"]

        for vessel_name in VEIN_VESSELS:
            vessel_item = case_data["veins"].get(vessel_name, None)
            vessel_arr = vessel_item["array"] if vessel_item is not None else None
            result["vein"][vessel_name] = _build_one_vessel_feature(
                tumor_v, vessel_arr, spacing_v
            )
    else:
        for vessel_name in VEIN_VESSELS:
            result["vein"][vessel_name] = {
                "min_distance_mm": None,
                "contact": None
            }

    return result