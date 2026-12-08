
import numpy as np
from scipy import ndimage
from utils.image_utils import masked_mean

ROI_MARGIN = 6


def _to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


def _get_bbox(mask_arr, margin=ROI_MARGIN):
    m = _to_binary(mask_arr)
    coords = np.argwhere(m > 0)
    if len(coords) == 0:
        return None

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    shape = np.array(mask_arr.shape)

    mins = np.maximum(mins - margin, 0)
    maxs = np.minimum(maxs + margin, shape)

    return tuple(slice(int(mins[i]), int(maxs[i])) for i in range(3))


def _crop(arr, bbox):
    if bbox is None:
        return arr
    return arr[bbox]


def _make_core(mask_arr, iterations=2):
    m = _to_binary(mask_arr)
    core = ndimage.binary_erosion(m, iterations=iterations)
    return core.astype(np.uint8)


def _make_inner_ring(mask_arr, iterations=2):
    m = _to_binary(mask_arr)
    core = _make_core(mask_arr, iterations=iterations)
    inner = np.logical_and(m > 0, core == 0)
    return inner.astype(np.uint8)


def _make_outer_ring(mask_arr, iterations=2):
    m = _to_binary(mask_arr)
    dilated = ndimage.binary_dilation(m, iterations=iterations)
    outer = np.logical_and(dilated, m == 0)
    return outer.astype(np.uint8)


def _gradient_magnitude_3d(image_arr):
    gz, gy, gx = np.gradient(image_arr.astype(np.float32))
    grad = np.sqrt(gx * gx + gy * gy + gz * gz)
    return grad


def extract_boundary_features(case_data):
    result = {
        "core_mean_A": None,
        "inner_ring_mean_A": None,
        "outer_ring_mean_A": None,
        "contrast_core_outer_A": None,
        "contrast_inner_outer_A": None,
        "boundary_grad_mean_A": None,
        "boundary_grad_std_A": None,
        "boundary": "未知"
    }

    if case_data["image_A"] is None or "tumor" not in case_data["masks_A"]:
        return result

    image_a = case_data["image_A"]["array"]
    tumor_a = case_data["masks_A"]["tumor"]["array"]

    if (tumor_a > 0).sum() == 0:
        return result

    bbox = _get_bbox(tumor_a, margin=ROI_MARGIN)
    image_c = _crop(image_a, bbox)
    tumor_c = _crop(tumor_a, bbox)

    core = _make_core(tumor_c, iterations=2)
    inner_ring = _make_inner_ring(tumor_c, iterations=2)
    outer_ring = _make_outer_ring(tumor_c, iterations=2)

    core_mean = masked_mean(image_c, core)
    inner_mean = masked_mean(image_c, inner_ring)
    outer_mean = masked_mean(image_c, outer_ring)

    result["core_mean_A"] = round(core_mean, 2) if core_mean is not None else None
    result["inner_ring_mean_A"] = round(inner_mean, 2) if inner_mean is not None else None
    result["outer_ring_mean_A"] = round(outer_mean, 2) if outer_mean is not None else None

    c1 = None
    c2 = None
    if core_mean is not None and outer_mean is not None:
        c1 = abs(core_mean - outer_mean)
        result["contrast_core_outer_A"] = round(c1, 2)

    if inner_mean is not None and outer_mean is not None:
        c2 = abs(inner_mean - outer_mean)
        result["contrast_inner_outer_A"] = round(c2, 2)

    grad = _gradient_magnitude_3d(image_c)
    boundary_band = np.logical_or(inner_ring > 0, outer_ring > 0)

    if boundary_band.sum() > 0:
        grad_vals = grad[boundary_band]
        g_mean = float(np.mean(grad_vals))
        g_std = float(np.std(grad_vals))
        result["boundary_grad_mean_A"] = round(g_mean, 2)
        result["boundary_grad_std_A"] = round(g_std, 2)
    else:
        g_mean = None
        g_std = None

    if c1 is None or c2 is None or g_mean is None:
        result["boundary"] = "未知"
        return result

    if c2 >= 18 and g_mean >= 22 and (g_std is not None and g_std <= 18):
        result["boundary"] = "清"
    elif c2 >= 8 or c1 >= 15 or g_mean >= 10:
        result["boundary"] = "欠清"
    else:
        result["boundary"] = "欠清"

    return result
