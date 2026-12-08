
import numpy as np
from scipy import ndimage

ROI_MARGIN = 12


def _to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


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


def min_distance_mm(mask1, mask2, spacing_xyz):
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


def is_contact(mask1, mask2, iterations=1):
    m1 = _to_binary(mask1)
    m2 = _to_binary(mask2)
    if m1.sum() == 0 or m2.sum() == 0:
        return False

    bbox = _get_union_bbox(m1, m2, margin=2)
    m1c = _crop(m1, bbox)
    m2c = _crop(m2, bbox)

    dilated = ndimage.binary_dilation(m1c, iterations=iterations)
    return bool(np.logical_and(dilated, m2c).sum() > 0)


def _build_one_relation(tumor_mask, organ_mask, spacing_xyz):
    if organ_mask is None:
        return {
            "distance_mm": None,
            "contact": None
        }

    d = min_distance_mm(tumor_mask, organ_mask, spacing_xyz)
    c = is_contact(tumor_mask, organ_mask)
    return {
        "distance_mm": None if d is None else round(d, 2),
        "contact": c
    }


def extract_relation_features(case_data):
    result = {}

    if "tumor" not in case_data["masks_A"]:
        return {
            "duodenum": {"distance_mm": None, "contact": None},
            "stomach": {"distance_mm": None, "contact": None},
            "liver": {"distance_mm": None, "contact": None},
            "spleen": {"distance_mm": None, "contact": None},
            "gallbladder": {"distance_mm": None, "contact": None},
        }

    tumor = case_data["masks_A"]["tumor"]["array"]
    spacing = case_data["image_A"]["spacing"]

    for organ_name in ["duodenum", "stomach", "liver", "spleen", "gallbladder"]:
        organ_mask = case_data["masks_A"].get(organ_name, None)
        organ_arr = organ_mask["array"] if organ_mask is not None else None
        result[organ_name] = _build_one_relation(tumor, organ_arr, spacing)

    return result
