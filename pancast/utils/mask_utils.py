import numpy as np


def to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


def get_bbox(mask_arr):
    coords = np.argwhere(mask_arr > 0)
    if len(coords) == 0:
        return None
    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)
    return {
        "zmin": int(zmin), "zmax": int(zmax),
        "ymin": int(ymin), "ymax": int(ymax),
        "xmin": int(xmin), "xmax": int(xmax)
    }


def get_centroid(mask_arr):
    coords = np.argwhere(mask_arr > 0)
    if len(coords) == 0:
        return None
    centroid = coords.mean(axis=0)
    return {
        "z": float(centroid[0]),
        "y": float(centroid[1]),
        "x": float(centroid[2])
    }


def get_volume_ml(mask_arr, spacing_xyz):
    """
    mask_arr: z,y,x
    spacing_xyz: x,y,z (mm)
    """
    voxel_mm3 = spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]
    return float((mask_arr > 0).sum() * voxel_mm3 / 1000.0)