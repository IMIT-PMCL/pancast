import numpy as np


def masked_mean(image_arr, mask_arr):
    vals = image_arr[mask_arr > 0]
    if vals.size == 0:
        return None
    return float(vals.mean())


def masked_std(image_arr, mask_arr):
    vals = image_arr[mask_arr > 0]
    if vals.size == 0:
        return None
    return float(vals.std())


def masked_median(image_arr, mask_arr):
    vals = image_arr[mask_arr > 0]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def masked_percentile(image_arr, mask_arr, q):
    vals = image_arr[mask_arr > 0]
    if vals.size == 0:
        return None
    return float(np.percentile(vals, q))


def masked_mean_excluding(image_arr, include_mask_arr, exclude_mask_arr):
    """
    在 include_mask 内，但不在 exclude_mask 内，求均值
    """
    region = (include_mask_arr > 0) & (exclude_mask_arr == 0)
    vals = image_arr[region]
    if vals.size == 0:
        return None
    return float(vals.mean())