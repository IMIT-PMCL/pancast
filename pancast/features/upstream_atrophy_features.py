import numpy as np
from scipy import ndimage


MARGIN_MM = 12.0
MIN_PANCREAS_LEN_MM = 40.0
MIN_SEG_LEN_MM = 10.0
POS_RATIO_TH = 0.70
POS_UP_THICK_MM = 10.0


def _to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


def _get_coords_zyx(mask_arr):
    coords = np.argwhere(mask_arr > 0)  # z, y, x
    if len(coords) == 0:
        return None
    return coords


def _zyx_to_phys_xyz(coords_zyx, spacing_xyz):
    """
    coords_zyx: N x 3, 顺序为 z,y,x
    spacing_xyz: x,y,z
    返回物理坐标 xyz(mm)
    """
    x = coords_zyx[:, 2] * spacing_xyz[0]
    y = coords_zyx[:, 1] * spacing_xyz[1]
    z = coords_zyx[:, 0] * spacing_xyz[2]
    return np.stack([x, y, z], axis=1).astype(np.float64)


def _pca_long_axis(points_xyz):
    center = points_xyz.mean(axis=0, keepdims=True)
    x = points_xyz - center
    cov = np.cov(x.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    return center[0], axis


def _project_to_axis(points_xyz, center_xyz, axis_xyz):
    return (points_xyz - center_xyz) @ axis_xyz


def _segment_length_mm(proj_vals):
    if proj_vals is None or len(proj_vals) == 0:
        return 0.0
    return float(proj_vals.max() - proj_vals.min())


def _median_thickness_mm(dt_inside_mm, coords_zyx, select_mask):
    if select_mask.sum() == 0:
        return None
    sel_coords = coords_zyx[select_mask]
    vals = dt_inside_mm[sel_coords[:, 0], sel_coords[:, 1], sel_coords[:, 2]] * 2.0
    if vals.size == 0:
        return None
    return float(np.median(vals))


def _volume_per_cm_ml(select_mask, spacing_xyz, seg_len_mm):
    if select_mask.sum() == 0 or seg_len_mm <= 1e-6:
        return None
    voxel_vol_ml = (spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]) / 1000.0
    vol_ml = float(select_mask.sum()) * voxel_vol_ml
    seg_len_cm = seg_len_mm / 10.0
    if seg_len_cm <= 1e-6:
        return None
    return float(vol_ml / seg_len_cm)


def _orient_axis_head_to_tail(case_data, pancreas_mask, spacing_xyz):
    """
    把 PCA 轴方向统一成：投影值越大，越靠胰尾。
    优先用 duodenum / spleen 来定向。
    """
    pancreas_coords_zyx = _get_coords_zyx(pancreas_mask)
    pancreas_pts_xyz = _zyx_to_phys_xyz(pancreas_coords_zyx, spacing_xyz)
    center_xyz, axis_xyz = _pca_long_axis(pancreas_pts_xyz)

    duo_proj = None
    spl_proj = None

    if "duodenum" in case_data["masks_A"]:
        duo_coords = _get_coords_zyx(case_data["masks_A"]["duodenum"]["array"])
        if duo_coords is not None:
            duo_pts = _zyx_to_phys_xyz(duo_coords, spacing_xyz)
            duo_proj = _project_to_axis(duo_pts, center_xyz, axis_xyz).mean()

    if "spleen" in case_data["masks_A"]:
        spl_coords = _get_coords_zyx(case_data["masks_A"]["spleen"]["array"])
        if spl_coords is not None:
            spl_pts = _zyx_to_phys_xyz(spl_coords, spacing_xyz)
            spl_proj = _project_to_axis(spl_pts, center_xyz, axis_xyz).mean()

    # 目标：脾脏在“尾侧”，即投影更大；十二指肠在“头侧”，即投影更小
    if duo_proj is not None and spl_proj is not None:
        if spl_proj < duo_proj:
            axis_xyz = -axis_xyz
    elif spl_proj is not None:
        if spl_proj < 0:
            axis_xyz = -axis_xyz
    elif duo_proj is not None:
        if duo_proj > 0:
            axis_xyz = -axis_xyz

    return center_xyz, axis_xyz


def extract_upstream_atrophy_features(case_data):
    result = {
        "assessable": False,
        "upstream_parenchyma_atrophy": None,   # "有" / "无" / None
        "upstream_thickness_mm": None,
        "downstream_thickness_mm": None,
        "atrophy_ratio": None,
        "upstream_volume_per_cm_ml": None,
        "downstream_volume_per_cm_ml": None,
        "tumor_axis_range_norm": None,
        "reason": []
    }

    if case_data.get("image_A") is None:
        result["reason"].append("缺少A期影像")
        return result

    if "pancreas" not in case_data["masks_A"]:
        result["reason"].append("缺少pancreas_A mask")
        return result

    if "tumor" not in case_data["masks_A"]:
        result["reason"].append("缺少tumA mask")
        return result

    pancreas = _to_binary(case_data["masks_A"]["pancreas"]["array"])
    tumor = _to_binary(case_data["masks_A"]["tumor"]["array"])
    spacing_xyz = case_data["image_A"]["spacing"]  # x,y,z

    if pancreas.sum() == 0:
        result["reason"].append("pancreas_A为空")
        return result

    if tumor.sum() == 0:
        result["reason"].append("tumA为空")
        return result

    pancreas_coords_zyx = _get_coords_zyx(pancreas)
    tumor_coords_zyx = _get_coords_zyx(tumor)

    pancreas_pts_xyz = _zyx_to_phys_xyz(pancreas_coords_zyx, spacing_xyz)
    tumor_pts_xyz = _zyx_to_phys_xyz(tumor_coords_zyx, spacing_xyz)

    center_xyz, axis_xyz = _orient_axis_head_to_tail(case_data, pancreas, spacing_xyz)

    pancreas_proj = _project_to_axis(pancreas_pts_xyz, center_xyz, axis_xyz)
    tumor_proj = _project_to_axis(tumor_pts_xyz, center_xyz, axis_xyz)

    pmin, pmax = pancreas_proj.min(), pancreas_proj.max()
    tmin, tmax = tumor_proj.min(), tumor_proj.max()

    pancreas_len_mm = float(pmax - pmin)
    if pancreas_len_mm < MIN_PANCREAS_LEN_MM:
        result["reason"].append(f"胰腺长轴过短({pancreas_len_mm:.1f}mm)")
        return result

    tmin_n = float((tmin - pmin) / (pancreas_len_mm + 1e-8))
    tmax_n = float((tmax - pmin) / (pancreas_len_mm + 1e-8))
    tcenter_n = 0.5 * (tmin_n + tmax_n)
    result["tumor_axis_range_norm"] = [round(tmin_n, 3), round(tmax_n, 3)]

    # 胰尾病灶时，“上游萎缩”意义通常不大，先不强判
    if tcenter_n >= 0.75:
        result["reason"].append("病灶位于胰尾侧，上游胰腺评估意义有限")
        return result

    margin_n = MARGIN_MM / (pancreas_len_mm + 1e-8)
    upstream_start_n = min(1.0, tmax_n + margin_n)
    downstream_end_n = max(0.0, tmin_n - margin_n)

    pancreas_proj_n = (pancreas_proj - pmin) / (pancreas_len_mm + 1e-8)

    upstream_mask = pancreas_proj_n >= upstream_start_n
    downstream_mask = pancreas_proj_n <= downstream_end_n

    upstream_len_mm = _segment_length_mm(pancreas_proj[upstream_mask])
    downstream_len_mm = _segment_length_mm(pancreas_proj[downstream_mask])

    if upstream_mask.sum() == 0 or upstream_len_mm < MIN_SEG_LEN_MM:
        result["reason"].append(f"上游可评估胰腺过短({upstream_len_mm:.1f}mm)")
        return result

    if downstream_mask.sum() == 0 or downstream_len_mm < MIN_SEG_LEN_MM:
        result["reason"].append(f"下游对照胰腺过短({downstream_len_mm:.1f}mm)")
        return result

    # pancreas 内部到边界的距离(mm)
    dt_inside_mm = ndimage.distance_transform_edt(
        pancreas > 0,
        sampling=[spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]]
    )

    up_thick = _median_thickness_mm(dt_inside_mm, pancreas_coords_zyx, upstream_mask)
    down_thick = _median_thickness_mm(dt_inside_mm, pancreas_coords_zyx, downstream_mask)

    if up_thick is None or down_thick is None or down_thick <= 1e-6:
        result["reason"].append("厚度计算失败")
        return result

    ratio = float(up_thick / down_thick)

    up_vpcm = _volume_per_cm_ml(upstream_mask, spacing_xyz, upstream_len_mm)
    down_vpcm = _volume_per_cm_ml(downstream_mask, spacing_xyz, downstream_len_mm)

    result["assessable"] = True
    result["upstream_thickness_mm"] = round(up_thick, 2)
    result["downstream_thickness_mm"] = round(down_thick, 2)
    result["atrophy_ratio"] = round(ratio, 3)
    result["upstream_volume_per_cm_ml"] = round(up_vpcm, 3) if up_vpcm is not None else None
    result["downstream_volume_per_cm_ml"] = round(down_vpcm, 3) if down_vpcm is not None else None

    if ratio < POS_RATIO_TH and up_thick < POS_UP_THICK_MM:
        result["upstream_parenchyma_atrophy"] = "有"
        result["reason"].append(
            f"上游厚度降低: upstream={up_thick:.2f}mm, downstream={down_thick:.2f}mm, ratio={ratio:.3f}"
        )
    else:
        result["upstream_parenchyma_atrophy"] = "无"
        result["reason"].append(
            f"未达萎缩阈值: upstream={up_thick:.2f}mm, downstream={down_thick:.2f}mm, ratio={ratio:.3f}"
        )

    return result