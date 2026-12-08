import itertools
import math
import os

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import cKDTree


# 距离阈值可以根据你的 CTA 层厚/重采样 spacing 后续再调。
# <= HIGH：比较可靠的起源连接；HIGH~SUSPECT：疑似连接；> SUSPECT：不强行判断起源。
HIGH_ORIGIN_DIST_MM = 3.0
SUSPECT_ORIGIN_DIST_MM = 7.0
AMBIGUOUS_MARGIN_MM = 2.0
NORMAL_PRIORITY_MARGIN_MM = float(os.environ.get("ARTERIAL_VARIANT_NORMAL_PRIORITY_MARGIN_MM", "1.5"))
# RHA/LHA ???????????? CHA ???CHA mask ?? PHA??
# ?? RHA/LHA ?? SMA/CA/aorta ?????????????? CHA?
# ? CHA ??????????????????????? mask ????????
HEPATIC_NORMAL_ACCEPT_MM = float(os.environ.get("ARTERIAL_VARIANT_HEPATIC_NORMAL_ACCEPT_MM", "12.0"))
HEPATIC_VARIANT_ADVANTAGE_MM = float(os.environ.get("ARTERIAL_VARIANT_HEPATIC_VARIANT_ADVANTAGE_MM", "8.0"))
# SA ?? RHA/LHA ????????????????????? structured/debug ??
ALLOW_HEPATIC_SA_ORIGIN_REPORT = os.environ.get(
    "ARTERIAL_VARIANT_ALLOW_HEPATIC_SA_ORIGIN_REPORT", "0"
).strip().lower() in {"1", "true", "yes", "y", "on"}
# CHA ? CA/SA ???????????CHA->SA ??????????
ALLOW_CHA_SA_ORIGIN_REPORT = os.environ.get(
    "ARTERIAL_VARIANT_ALLOW_CHA_SA_ORIGIN_REPORT", "0"
).strip().lower() in {"1", "true", "yes", "y", "on"}
CHA_SA_ADVANTAGE_MM = float(os.environ.get("ARTERIAL_VARIANT_CHA_SA_ADVANTAGE_MM", "8.0"))
CHA_SMA_HIGH_DIST_MM = float(os.environ.get("ARTERIAL_VARIANT_CHA_SMA_HIGH_DIST_MM", "2.5"))
CHA_SMA_SUSPECT_DIST_MM = float(os.environ.get("ARTERIAL_VARIANT_CHA_SMA_SUSPECT_DIST_MM", "4.0"))
CHA_SMA_MIN_MARGIN_MM = float(os.environ.get("ARTERIAL_VARIANT_CHA_SMA_MIN_MARGIN_MM", "3.0"))
CHA_SMA_MAX_ANGLE_DEG = float(os.environ.get("ARTERIAL_VARIANT_CHA_SMA_MAX_ANGLE_DEG", "45.0"))
CHA_SMA_MIN_SUPPORT_POINTS = int(os.environ.get("ARTERIAL_VARIANT_CHA_SMA_MIN_SUPPORT_POINTS", "3"))
CHA_SMA_SAMPLE_COUNT = int(os.environ.get("ARTERIAL_VARIANT_CHA_SMA_SAMPLE_COUNT", "8"))
MIN_CHILD_VOXELS = int(os.environ.get("ARTERIAL_VARIANT_MIN_CHILD_VOXELS", "20"))
MIN_PARENT_VOXELS = int(os.environ.get("ARTERIAL_VARIANT_MIN_PARENT_VOXELS", "20"))
REPORT_NEGATIVE_WHEN_UNASSESSABLE = os.environ.get(
    "ARTERIAL_VARIANT_REPORT_NEGATIVE_WHEN_UNASSESSABLE", "1"
).strip().lower() in {"1", "true", "yes", "y", "on"}
# 加速参数：默认使用 fast 模式，避免 3D BinaryThinning 和全量 mask 距离计算。
# 需要回到旧版精细模式时，在 CMD 里设置：set ARTERIAL_VARIANT_MODE=full
# 需要直接跳过时：set ARTERIAL_VARIANT_MODE=skip
MAX_QUERY_POINTS = int(os.environ.get("ARTERIAL_VARIANT_MAX_QUERY_POINTS", "20000"))
MAX_PCA_POINTS = int(os.environ.get("ARTERIAL_VARIANT_MAX_PCA_POINTS", "30000"))


def _variant_mode():
    return os.environ.get("ARTERIAL_VARIANT_MODE", "fast").strip().lower()


def _skip_mask_distance():
    # fast 模式默认不计算全量 mask-to-mask 最近距离，只用端点到父血管距离判断起源。
    val = os.environ.get("ARTERIAL_VARIANT_SKIP_MASK_DISTANCE", "")
    if val.strip():
        return val.strip().lower() in {"1", "true", "yes", "y", "on"}
    return _variant_mode() != "full"

# 当前已有的血管标签；后续如果补了 LGA/PHA/GDA/aorta，这里已经预留。
CN_NAME = {
    "LHA": "肝左动脉",
    "RHA": "肝右动脉",
    "CHA": "肝总动脉",
    "PHA": "肝固有动脉",
    "CA": "腹腔干",
    "SMA": "肠系膜上动脉",
    "SA": "脾动脉",
    "LGA": "胃左动脉",
    "GDA": "胃十二指肠动脉",
    "aorta": "腹主动脉",
}


ORIGIN_CANDIDATES = {
    # CHA 正常应起自 CA；若起自 SMA，可直接报告为变异。
    "CHA": ["CA", "SMA", "SA", "aorta"],
    # LHA/RHA 正常应起自 CHA/PHA 系统；LHA 起自 LGA 需要有 LGA mask 才能可靠识别。
    "LHA": ["CHA", "PHA", "LGA", "SMA", "SA", "CA", "aorta"],
    "RHA": ["CHA", "PHA", "SMA", "CA", "SA", "aorta"],
}

NORMAL_ORIGIN_GROUP = {
    "CHA": ["CA"],
    "LHA": ["CHA", "PHA"],
    "RHA": ["CHA", "PHA"],
}


REPORT_PRIORITY = {
    "CHA": 0,
    "RHA": 1,
    "LHA": 2,
}


def _to_binary(mask_arr):
    if mask_arr is None:
        return None
    return (mask_arr > 0).astype(np.uint8)


def _spacing_zyx(spacing_xyz):
    return np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)


def _safe_round(x, ndigits=2):
    if x is None:
        return None
    try:
        if not np.isfinite(float(x)):
            return None
        return round(float(x), ndigits)
    except Exception:
        return None


def _sample_coords_evenly(coords, max_points):
    if max_points is not None and len(coords) > max_points:
        idx = np.linspace(0, len(coords) - 1, int(max_points)).astype(int)
        return coords[idx]
    return coords


def _candidate_endpoints_fast(mask_arr, spacing_xyz):
    """
    快速端点估计：不用 3D 骨架化，直接对血管 mask 体素做 PCA，
    取主轴两端作为近似端点。对起源识别足够快，通常几秒内完成。
    """
    mask = _to_binary(mask_arr)
    if mask is None or int(mask.sum()) == 0:
        return []

    coords_all = np.argwhere(mask > 0)
    if len(coords_all) == 0:
        return []
    if len(coords_all) == 1:
        return [coords_all[0]]

    coords = _sample_coords_evenly(coords_all, MAX_PCA_POINTS)
    spacing = _spacing_zyx(spacing_xyz)
    pts = coords.astype(float) * spacing[None, :]
    center = pts.mean(axis=0)
    centered = pts - center[None, :]

    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        proj = centered @ axis
        p1 = coords[int(np.argmin(proj))]
        p2 = coords[int(np.argmax(proj))]
        return [p1, p2]
    except Exception:
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        d1 = np.sum((coords - mins[None, :]) ** 2, axis=1)
        d2 = np.sum((coords - maxs[None, :]) ** 2, axis=1)
        return [coords[int(np.argmin(d1))], coords[int(np.argmin(d2))]]


def _largest_connected_component(mask_arr):
    mask = _to_binary(mask_arr)
    if mask is None or int(mask.sum()) == 0:
        return np.zeros_like(mask_arr, dtype=np.uint8) if mask_arr is not None else None

    labeled, num = ndimage.label(mask)
    if num <= 1:
        return mask

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    lab = int(np.argmax(counts))
    return (labeled == lab).astype(np.uint8)


def _skeletonize_3d(mask_arr):
    mask = _largest_connected_component(mask_arr)
    if mask is None or int(mask.sum()) == 0:
        return mask

    try:
        img = sitk.GetImageFromArray(mask.astype(np.uint8))
        skel = sitk.BinaryThinning(img)
        skel_arr = sitk.GetArrayFromImage(skel)
        skel_arr = (skel_arr > 0).astype(np.uint8)
        if int(skel_arr.sum()) > 1:
            return skel_arr
    except Exception:
        pass

    # BinaryThinning 失败时，用最大连通域自身做 PCA 端点 fallback。
    return np.zeros_like(mask, dtype=np.uint8)


def _build_graph_from_points(points):
    point_to_idx = {tuple(p): i for i, p in enumerate(points.tolist())}
    graph = {i: [] for i in range(len(points))}
    offsets = [o for o in itertools.product([-1, 0, 1], repeat=3) if o != (0, 0, 0)]

    for i, p in enumerate(points):
        z, y, x = [int(v) for v in p]
        for dz, dy, dx in offsets:
            j = point_to_idx.get((z + dz, y + dy, x + dx))
            if j is not None:
                graph[i].append(j)
    return graph


def _farthest_pair_by_pca(mask_arr, spacing_xyz):
    mask = _largest_connected_component(mask_arr)
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        return []
    if len(coords) == 1:
        return [coords[0]]

    spacing = _spacing_zyx(spacing_xyz)
    pts = coords.astype(float) * spacing[None, :]
    center = pts.mean(axis=0)
    centered = pts - center[None, :]

    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        proj = centered @ axis
        p1 = coords[int(np.argmin(proj))]
        p2 = coords[int(np.argmax(proj))]
        return [p1, p2]
    except Exception:
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        # 选择距离 bbox 两端最近的两个体素作为 fallback。
        d1 = np.sum((coords - mins[None, :]) ** 2, axis=1)
        d2 = np.sum((coords - maxs[None, :]) ** 2, axis=1)
        return [coords[int(np.argmin(d1))], coords[int(np.argmin(d2))]]


def _candidate_endpoints(mask_arr, spacing_xyz):
    # 默认 fast：跳过 SimpleITK BinaryThinning。该步骤在 512×512×数百层上非常慢。
    if _variant_mode() != "full":
        return _candidate_endpoints_fast(mask_arr, spacing_xyz)

    skel = _skeletonize_3d(mask_arr)
    if skel is None:
        return []

    pts = np.argwhere(skel > 0)
    if len(pts) >= 2:
        graph = _build_graph_from_points(pts)
        endpoint_ids = [i for i, neigh in graph.items() if len(neigh) <= 1]

        # 中心线有多个端点时，取物理距离最远的一对，通常对应主干两端。
        if len(endpoint_ids) >= 2:
            spacing = _spacing_zyx(spacing_xyz)
            ep = pts[endpoint_ids]
            ep_phys = ep.astype(float) * spacing[None, :]
            max_d = -1.0
            best_pair = (endpoint_ids[0], endpoint_ids[1])
            for i in range(len(endpoint_ids)):
                for j in range(i + 1, len(endpoint_ids)):
                    d = float(np.linalg.norm(ep_phys[i] - ep_phys[j]))
                    if d > max_d:
                        max_d = d
                        best_pair = (endpoint_ids[i], endpoint_ids[j])
            return [pts[best_pair[0]], pts[best_pair[1]]]

        # 没有明确端点时，中心线点做 PCA fallback。
        return _farthest_pair_by_pca(skel, spacing_xyz)

    return _farthest_pair_by_pca(mask_arr, spacing_xyz)


def _coords_phys(mask_arr, spacing_xyz, max_points=None):
    coords = np.argwhere(_to_binary(mask_arr) > 0)
    if len(coords) == 0:
        return coords, np.empty((0, 3), dtype=float)

    coords = _sample_coords_evenly(coords, max_points)

    phys = coords.astype(float) * _spacing_zyx(spacing_xyz)[None, :]
    return coords, phys


def _min_dist_between_masks(mask1, mask2, spacing_xyz):
    if _skip_mask_distance():
        return None

    m1 = _to_binary(mask1)
    m2 = _to_binary(mask2)
    if m1 is None or m2 is None or int(m1.sum()) == 0 or int(m2.sum()) == 0:
        return None

    _, p1 = _coords_phys(m1, spacing_xyz, max_points=MAX_QUERY_POINTS)
    _, p2 = _coords_phys(m2, spacing_xyz, max_points=MAX_QUERY_POINTS)
    if len(p1) == 0 or len(p2) == 0:
        return None

    tree = cKDTree(p2)
    d, _ = tree.query(p1, k=1)
    return float(np.min(d))


def _endpoint_distances_to_parent(endpoints_zyx, parent_mask, spacing_xyz, parent_name=None, parent_phys_cache=None):
    parent = _to_binary(parent_mask)
    if parent is None or int(parent.sum()) == 0 or not endpoints_zyx:
        return []

    cache_key = parent_name or id(parent_mask)
    parent_phys = None
    if parent_phys_cache is not None and cache_key in parent_phys_cache:
        parent_phys = parent_phys_cache[cache_key]
    else:
        _, parent_phys = _coords_phys(parent, spacing_xyz, max_points=MAX_QUERY_POINTS)
        if parent_phys_cache is not None:
            parent_phys_cache[cache_key] = parent_phys

    if len(parent_phys) == 0:
        return []

    tree = cKDTree(parent_phys)
    ep = np.asarray(endpoints_zyx, dtype=float) * _spacing_zyx(spacing_xyz)[None, :]
    d, _ = tree.query(ep, k=1)
    return [float(x) for x in np.asarray(d).ravel().tolist()]


def _parent_phys_points(parent_mask, spacing_xyz, parent_name=None, parent_phys_cache=None):
    parent = _to_binary(parent_mask)
    if parent is None or int(parent.sum()) == 0:
        return np.empty((0, 3), dtype=float)

    cache_key = parent_name or id(parent_mask)
    if parent_phys_cache is not None and cache_key in parent_phys_cache:
        return parent_phys_cache[cache_key]

    _, parent_phys = _coords_phys(parent, spacing_xyz, max_points=MAX_QUERY_POINTS)
    if parent_phys_cache is not None:
        parent_phys_cache[cache_key] = parent_phys
    return parent_phys


def _vector_angle_deg(v1, v2):
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cosine = float(np.dot(v1, v2) / (n1 * n2))
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _proximal_axis_samples(mask_arr, spacing_xyz, parent_mask, parent_name=None, parent_phys_cache=None, sample_count=8):
    """Return child-vessel points ordered from the parent-nearest PCA end inward."""
    mask = _largest_connected_component(mask_arr)
    if mask is None or int(mask.sum()) == 0:
        return np.empty((0, 3), dtype=float)

    coords_all = np.argwhere(mask > 0)
    if len(coords_all) == 0:
        return np.empty((0, 3), dtype=float)

    spacing = _spacing_zyx(spacing_xyz)
    coords = _sample_coords_evenly(coords_all, MAX_PCA_POINTS)
    pts = coords.astype(float) * spacing[None, :]
    if len(pts) <= 1:
        return pts

    center = pts.mean(axis=0)
    centered = pts - center[None, :]
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
    except Exception:
        axis = centered[np.argmax(np.linalg.norm(centered, axis=1))]
        norm = np.linalg.norm(axis)
        if norm < 1e-6:
            return pts[:1]
        axis = axis / norm

    proj = centered @ axis
    order_lo = np.argsort(proj)
    order_hi = order_lo[::-1]
    parent_phys = _parent_phys_points(parent_mask, spacing_xyz, parent_name=parent_name, parent_phys_cache=parent_phys_cache)
    if len(parent_phys) == 0:
        return pts[order_lo[:sample_count]]

    tree = cKDTree(parent_phys)
    lo_d = float(tree.query(pts[order_lo[0]], k=1)[0])
    hi_d = float(tree.query(pts[order_hi[0]], k=1)[0])
    order = order_lo if lo_d <= hi_d else order_hi
    return pts[order[:max(1, int(sample_count))]]


def _cha_sma_support_metrics(child_mask, sma_mask, spacing_xyz, parent_phys_cache=None):
    samples = _proximal_axis_samples(
        child_mask,
        spacing_xyz,
        sma_mask,
        parent_name="SMA",
        parent_phys_cache=parent_phys_cache,
        sample_count=CHA_SMA_SAMPLE_COUNT,
    )
    sma_phys = _parent_phys_points(sma_mask, spacing_xyz, parent_name="SMA", parent_phys_cache=parent_phys_cache)
    if len(samples) == 0 or len(sma_phys) == 0:
        return {"support_points": 0, "angle_deg": None, "nearest_sma_distance_mm": None}

    tree = cKDTree(sma_phys)
    dists, idxs = tree.query(samples, k=1)
    dists = np.asarray(dists, dtype=float).ravel()
    idxs = np.asarray(idxs).ravel()
    support_points = int(np.sum(dists <= CHA_SMA_SUSPECT_DIST_MM))

    angle_deg = None
    if len(samples) >= 2 and len(idxs) >= 1:
        cha_endpoint = samples[0]
        cha_inner_point = samples[min(len(samples) - 1, max(1, min(3, len(samples) - 1)))]
        nearest_sma_point = sma_phys[int(idxs[0])]
        cha_proximal_direction = cha_endpoint - cha_inner_point
        to_sma_direction = nearest_sma_point - cha_endpoint
        angle_deg = _vector_angle_deg(cha_proximal_direction, to_sma_direction)

    return {
        "support_points": support_points,
        "angle_deg": _safe_round(angle_deg),
        "nearest_sma_distance_mm": _safe_round(float(dists[0]) if len(dists) else None),
    }


def _get_available_artery_masks(case_data):
    masks = {}
    for name, item in case_data.get("arteries", {}).items():
        if item is None:
            continue
        arr = item.get("array")
        if arr is not None:
            masks[name] = _to_binary(arr)

    # 如果后续把 aorta/LGA/PHA/GDA 放在器官或动脉 map 中，这里都能兼容。
    for name in ["aorta", "LGA", "PHA", "GDA"]:
        if name not in masks:
            item = case_data.get("masks_A", {}).get(name)
            if item is not None and item.get("array") is not None:
                masks[name] = _to_binary(item.get("array"))
    return masks


def _empty_origin_result(child_name, reason):
    return {
        "vessel": child_name,
        "vessel_cn": CN_NAME.get(child_name, child_name),
        "available": False,
        "voxel_count": 0,
        "origin": None,
        "origin_cn": None,
        "origin_status": "unknown",
        "confidence": "unknown",
        "endpoint_distance_mm": None,
        "mask_distance_mm": None,
        "ambiguous": False,
        "candidate_distances": [],
        "reason": reason,
    }


def _voxel_count(mask_arr):
    mask = _to_binary(mask_arr)
    if mask is None:
        return 0
    return int(mask.sum())


def _prefer_normal_origin(child_name, candidates):
    """When normal and variant parents are similarly close, prefer normal anatomy."""
    normal_parents = set(NORMAL_ORIGIN_GROUP.get(child_name, []))
    if not normal_parents:
        return None

    usable = [x for x in candidates if x.get("best_distance_mm") is not None]
    if not usable:
        return None

    best = usable[0]
    best_d = best.get("best_distance_mm")
    normal_candidates = [
        x for x in usable
        if x.get("parent") in normal_parents and x.get("best_distance_mm") <= SUSPECT_ORIGIN_DIST_MM
    ]
    if not normal_candidates:
        return None

    normal_best = sorted(normal_candidates, key=lambda x: x.get("best_distance_mm"))[0]
    normal_d = normal_best.get("best_distance_mm")
    if best.get("parent") in normal_parents:
        return best
    if normal_d is not None and best_d is not None and (normal_d - best_d) <= NORMAL_PRIORITY_MARGIN_MM:
        return normal_best
    return None


def _candidate_by_parent(candidates, parent):
    for item in candidates:
        if item.get("parent") == parent:
            return item
    return None


def _unknown_origin_result(child_name, child_voxels, candidates, reason):
    return {
        "vessel": child_name,
        "vessel_cn": CN_NAME.get(child_name, child_name),
        "available": True,
        "voxel_count": child_voxels,
        "origin": None,
        "origin_cn": None,
        "origin_status": "unknown",
        "confidence": "unknown",
        "endpoint_distance_mm": None,
        "mask_distance_mm": None,
        "ambiguous": True,
        "candidate_distances": candidates,
        "reason": reason,
    }


def _apply_strict_origin_policy(child_name, best, candidates, child_voxels, masks=None, spacing_xyz=None, parent_phys_cache=None):
    """Guard final origin calls against common mask-neighbor false positives."""
    best_parent = best.get("parent")
    best_d = best.get("best_distance_mm")

    if child_name in {"RHA", "LHA"}:
        cha = _candidate_by_parent(candidates, "CHA")
        cha_d = cha.get("best_distance_mm") if cha else None

        # In this project CHA mask includes PHA. If CHA/PHA is reasonably close,
        # prefer normal anatomy unless a variant parent is much closer.
        if best_parent not in NORMAL_ORIGIN_GROUP.get(child_name, []):
            if cha_d is not None and cha_d <= HEPATIC_NORMAL_ACCEPT_MM:
                if best_d is None or (cha_d - best_d) < HEPATIC_VARIANT_ADVANTAGE_MM:
                    return cha, "CHA/PHA ??????????????????? CHA?????????"

        # SA-origin hepatic arteries are very rare and often caused by mask
        # contact/adhesion near the splenic artery. Keep them out of final text
        # unless explicitly enabled.
        if best_parent == "SA" and not ALLOW_HEPATIC_SA_ORIGIN_REPORT:
            return None, "RHA/LHA ????????????????????"

    if child_name == "CHA" and best_parent == "SMA":
        sma = _candidate_by_parent(candidates, "SMA")
        sma_d = sma.get("best_distance_mm") if sma else None
        other_distances = [
            item.get("best_distance_mm")
            for item in candidates
            if item.get("parent") in {"CA", "SA", "aorta"} and item.get("best_distance_mm") is not None
        ]
        other_best_d = min(other_distances) if other_distances else None
        sma_margin = (other_best_d - sma_d) if other_best_d is not None and sma_d is not None else None

        if sma_d is None or sma_d > CHA_SMA_SUSPECT_DIST_MM:
            return None, f"CHA-SMA ?? {sma_d} mm ?????? {CHA_SMA_SUSPECT_DIST_MM} mm"
        if sma_margin is None or sma_margin < CHA_SMA_MIN_MARGIN_MM:
            return None, f"SMA ?????????????margin={_safe_round(sma_margin)} mm?"

        metrics = {}
        if masks is not None and spacing_xyz is not None:
            metrics = _cha_sma_support_metrics(
                masks.get("CHA"),
                masks.get("SMA"),
                spacing_xyz,
                parent_phys_cache=parent_phys_cache,
            )
        support_points = int(metrics.get("support_points") or 0)
        angle_deg = metrics.get("angle_deg")
        if support_points < CHA_SMA_MIN_SUPPORT_POINTS:
            return None, f"CHA-SMA ????????support_points={support_points}?"
        if angle_deg is None or angle_deg > CHA_SMA_MAX_ANGLE_DEG:
            return None, f"CHA ????? SMA ????angle={angle_deg} deg?"

        best = dict(best)
        best["cha_sma_margin_mm"] = _safe_round(sma_margin)
        best["cha_sma_support_points"] = support_points
        best["cha_sma_angle_deg"] = angle_deg
        best["confidence"] = "high" if sma_d <= CHA_SMA_HIGH_DIST_MM else "medium"
        return best, None

    if child_name == "CHA" and best_parent == "SA":
        if not ALLOW_CHA_SA_ORIGIN_REPORT:
            return None, "CHA ????????????????????"
        ca = _candidate_by_parent(candidates, "CA")
        ca_d = ca.get("best_distance_mm") if ca else None
        if ca_d is not None and best_d is not None and (ca_d - best_d) < CHA_SA_ADVANTAGE_MM:
            return None, "CHA ? CA/SA ????????????????????"

    return best, None


def _assess_origin(child_name, masks, spacing_xyz, parent_phys_cache=None):
    child_mask = masks.get(child_name)
    child_voxels = _voxel_count(child_mask)
    if child_voxels == 0:
        return _empty_origin_result(child_name, f"{CN_NAME.get(child_name, child_name)} mask 缺失或为空")
    if child_voxels < MIN_CHILD_VOXELS:
        out = _empty_origin_result(
            child_name,
            f"{CN_NAME.get(child_name, child_name)} mask 体素过少({child_voxels})，不做起源判断",
        )
        out["voxel_count"] = child_voxels
        return out

    endpoints = _candidate_endpoints(child_mask, spacing_xyz)
    if len(endpoints) == 0:
        return _empty_origin_result(child_name, f"{CN_NAME.get(child_name, child_name)} 无法提取端点")

    candidates = []
    for parent in ORIGIN_CANDIDATES.get(child_name, []):
        parent_mask = masks.get(parent)
        parent_voxels = _voxel_count(parent_mask)
        if parent_voxels < MIN_PARENT_VOXELS:
            continue

        ep_ds = _endpoint_distances_to_parent(endpoints, parent_mask, spacing_xyz, parent_name=parent, parent_phys_cache=parent_phys_cache)
        ep_d = min(ep_ds) if ep_ds else None
        mask_d = _min_dist_between_masks(child_mask, parent_mask, spacing_xyz)
        # 起源判断以“子血管两个端点到候选父血管的距离”为主。
        # 全局 mask 最小距离只作为辅助证据，避免血管空间邻近/交叉导致误判起源。
        best_d = ep_d if ep_d is not None else mask_d

        candidates.append({
            "parent": parent,
            "parent_cn": CN_NAME.get(parent, parent),
            "parent_voxel_count": parent_voxels,
            "endpoint_distance_mm": _safe_round(ep_d),
            "mask_distance_mm": _safe_round(mask_d),
            "best_distance_mm": _safe_round(best_d),
        })

    if not candidates:
        out = _empty_origin_result(child_name, "候选父血管 mask 均缺失或为空")
        out["available"] = True
        return out

    candidates.sort(key=lambda x: math.inf if x["best_distance_mm"] is None else x["best_distance_mm"])
    best = _prefer_normal_origin(child_name, candidates) or candidates[0]
    best, policy_reason = _apply_strict_origin_policy(child_name, best, candidates, child_voxels, masks=masks, spacing_xyz=spacing_xyz, parent_phys_cache=parent_phys_cache)
    if best is None:
        return _unknown_origin_result(child_name, child_voxels, candidates, policy_reason)
    best_d = best.get("best_distance_mm")

    if best_d is None or best_d > SUSPECT_ORIGIN_DIST_MM:
        return {
            "vessel": child_name,
            "vessel_cn": CN_NAME.get(child_name, child_name),
            "available": True,
            "voxel_count": child_voxels,
            "origin": None,
            "origin_cn": None,
            "origin_status": "unknown",
            "confidence": "unknown",
            "endpoint_distance_mm": None,
            "mask_distance_mm": None,
            "ambiguous": False,
            "candidate_distances": candidates,
            "reason": f"最近候选父血管距离超过阈值：{best_d} mm",
        }

    confidence = best.get("confidence") or ("high" if best_d <= HIGH_ORIGIN_DIST_MM else "medium")
    origin_status = "recognized" if confidence == "high" else "suspected"

    ambiguous = False
    if len(candidates) >= 2:
        second_d = candidates[1].get("best_distance_mm")
        if second_d is not None and best_d is not None and (second_d - best_d) <= AMBIGUOUS_MARGIN_MM:
            ambiguous = True
            if confidence == "high":
                confidence = "medium"
                origin_status = "suspected"

    return {
        "vessel": child_name,
        "vessel_cn": CN_NAME.get(child_name, child_name),
        "available": True,
        "voxel_count": child_voxels,
        "origin": best.get("parent"),
        "origin_cn": best.get("parent_cn"),
        "origin_status": origin_status,
        "confidence": confidence,
        "endpoint_distance_mm": best.get("endpoint_distance_mm"),
        "mask_distance_mm": best.get("mask_distance_mm"),
        "ambiguous": ambiguous,
        "candidate_distances": candidates,
        "reason": "" if not ambiguous else "最近两个候选父血管距离接近，判为疑似",
    }


def _is_normal_origin(vessel, origin):
    return origin in NORMAL_ORIGIN_GROUP.get(vessel, [])


def _variant_item_from_origin(origin_result):
    vessel = origin_result.get("vessel")
    origin = origin_result.get("origin")
    available = bool(origin_result.get("available"))
    status = origin_result.get("origin_status")

    if not available:
        return None

    # 明确/疑似识别到父血管。
    if origin is not None:
        if _is_normal_origin(vessel, origin):
            return None
        variant_status = "有" if status == "recognized" else "疑似"
        return {
            "status": variant_status,
            "vessel": vessel,
            "vessel_cn": origin_result.get("vessel_cn"),
            "origin": origin,
            "origin_cn": origin_result.get("origin_cn"),
            "text": f"{origin_result.get('vessel_cn')}起自{origin_result.get('origin_cn')}",
            "confidence": origin_result.get("confidence"),
            "endpoint_distance_mm": origin_result.get("endpoint_distance_mm"),
            "mask_distance_mm": origin_result.get("mask_distance_mm"),
            "reason": origin_result.get("reason", ""),
        }

    # 没识别到起源，但明显没法证明正常：结构化文本里记录，最终报告不写。
    # 这里不直接写到报告，是为了避免无依据地写“xxx起自未知”。
    return {
        "status": "疑似",
        "vessel": vessel,
        "vessel_cn": origin_result.get("vessel_cn"),
        "origin": None,
        "origin_cn": None,
        "text": f"疑似{origin_result.get('vessel_cn')}起源异常，起源未明确",
        "confidence": "low",
        "endpoint_distance_mm": None,
        "mask_distance_mm": None,
        "reason": origin_result.get("reason", "未能识别明确起源"),
    }


def _format_report_text(variant_items, all_normal):
    """
    按用户要求：
    1) 无变异：最终报告写“动脉变异：（-）”。
    2) 有变异且识别到起源：最终报告写“动脉变异：（+），xxx起自xxx”。
    3) 起源未知的疑似项只保留在 structured_text/variants 中，避免最终报告泛化。
    """
    if all_normal:
        return "动脉变异：（-）"

    if not variant_items:
        return "动脉变异：（-）" if REPORT_NEGATIVE_WHEN_UNASSESSABLE else ""

    ordered_items = sorted(variant_items, key=lambda x: REPORT_PRIORITY.get(x.get("vessel"), 99))

    known_parts = []
    for x in ordered_items:
        if x.get("origin") is None or not x.get("text"):
            continue
        text = x["text"]
        if x.get("status") == "疑似":
            text = "疑似" + text
        known_parts.append(text)

    if known_parts:
        return "动脉变异：（+），" + "；".join(known_parts)

    return "动脉变异：（-）" if REPORT_NEGATIVE_WHEN_UNASSESSABLE else ""

def _format_structured_text(variant_items, all_normal, availability_warnings):
    if all_normal:
        return "未识别到肝动脉变异。"

    if variant_items:
        parts = []
        for item in sorted(variant_items, key=lambda x: REPORT_PRIORITY.get(x.get("vessel"), 99)):
            if item.get("origin") is not None:
                parts.append(f"{item.get('status')}：{item.get('text')}")
            else:
                parts.append(f"{item.get('status')}：{item.get('text')}")
        return "；".join(parts) + "。"

    if availability_warnings:
        if REPORT_NEGATIVE_WHEN_UNASSESSABLE:
            return "未识别到明确肝动脉变异（评估不足：" + "；".join(availability_warnings) + "）。"
        return "肝动脉变异评估不足：" + "；".join(availability_warnings) + "。"
    return "未识别到明确肝动脉变异。"


def extract_arterial_variant_features(case_data):
    """
    基于 A 期动脉 mask 的中心线/端点近邻规则，判断肝动脉变异。

    当前重点支持：
    - 肝总动脉起自肠系膜上动脉
    - 右肝动脉起自肠系膜上动脉
    - 左肝动脉起源异常；如果后续有 LGA mask，可判断左肝动脉起自胃左动脉

    返回结果会进入 structured_report["artery"]["arterial_variant"]。
    """
    if _variant_mode() in {"skip", "off", "none", "false", "0"}:
        return {
            "available": False,
            "variant_status": "未评估",
            "display_in_text": False,
            "report_text": "",
            "structured_text": "肝动脉变异未评估：已按 ARTERIAL_VARIANT_MODE=skip 跳过。",
            "origin_assessments": {},
            "variants": [],
            "warnings": ["已跳过肝动脉变异评估"],
            "thresholds": {
                "high_origin_dist_mm": HIGH_ORIGIN_DIST_MM,
                "suspect_origin_dist_mm": SUSPECT_ORIGIN_DIST_MM,
                "ambiguous_margin_mm": AMBIGUOUS_MARGIN_MM,
                "mode": _variant_mode(),
            },
        }

    if case_data.get("image_A") is None:
        return {
            "available": False,
            "variant_status": "未评估",
            "display_in_text": False,
            "report_text": "",
            "structured_text": "肝动脉变异未评估：缺少动脉期 Image_A。",
            "origin_assessments": {},
            "variants": [],
            "warnings": ["缺少动脉期 Image_A"],
            "thresholds": {
                "high_origin_dist_mm": HIGH_ORIGIN_DIST_MM,
                "suspect_origin_dist_mm": SUSPECT_ORIGIN_DIST_MM,
            },
        }

    spacing_xyz = case_data["image_A"].get("spacing")
    masks = _get_available_artery_masks(case_data)

    origin_assessments = {}
    availability_warnings = []
    parent_phys_cache = {}
    for vessel in ["CHA", "RHA", "LHA"]:
        res = _assess_origin(vessel, masks, spacing_xyz, parent_phys_cache=parent_phys_cache)
        origin_assessments[vessel] = res
        if not res.get("available"):
            availability_warnings.append(res.get("reason") or f"{vessel} 不可评估")

    variant_items = []
    for vessel in ["CHA", "RHA", "LHA"]:
        item = _variant_item_from_origin(origin_assessments[vessel])
        if item is not None:
            # 如果只是“缺起源导致的疑似”，但正常父血管本身也缺失，可信度很低，仍保留结构化，不进最终文本。
            variant_items.append(item)

    # 只有在 CHA/RHA/LHA 都可评估、且均指向正常起源时，才在最终报告写“变异：无。”
    all_normal = True
    for vessel in ["CHA", "RHA", "LHA"]:
        res = origin_assessments[vessel]
        if not res.get("available") or res.get("origin") is None or not _is_normal_origin(vessel, res.get("origin")):
            all_normal = False
            break

    report_text = _format_report_text(variant_items, all_normal=all_normal)
    structured_text = _format_structured_text(
        variant_items,
        all_normal=all_normal,
        availability_warnings=availability_warnings,
    )

    assessable_complete = not availability_warnings and all(
        origin_assessments[vessel].get("available") and origin_assessments[vessel].get("origin") is not None
        for vessel in ["CHA", "RHA", "LHA"]
    )

    if all_normal:
        variant_status = "无"
    elif any(x.get("status") == "有" for x in variant_items):
        variant_status = "有"
    elif any(x.get("status") == "疑似" for x in variant_items):
        variant_status = "疑似"
    elif REPORT_NEGATIVE_WHEN_UNASSESSABLE:
        variant_status = "无"
    else:
        variant_status = "未明确"

    return {
        "available": True,
        "variant_status": variant_status,
        "display_in_text": bool(report_text),
        "report_text": report_text,
        "structured_text": structured_text,
        "assessable_complete": assessable_complete,
        "reported_default_negative": bool(report_text == "动脉变异：（-）" and not all_normal),
        "origin_assessments": origin_assessments,
        "variants": variant_items,
        "warnings": availability_warnings,
        "thresholds": {
            "high_origin_dist_mm": HIGH_ORIGIN_DIST_MM,
            "suspect_origin_dist_mm": SUSPECT_ORIGIN_DIST_MM,
            "ambiguous_margin_mm": AMBIGUOUS_MARGIN_MM,
            "normal_priority_margin_mm": NORMAL_PRIORITY_MARGIN_MM,
            "hepatic_normal_accept_mm": HEPATIC_NORMAL_ACCEPT_MM,
            "hepatic_variant_advantage_mm": HEPATIC_VARIANT_ADVANTAGE_MM,
            "allow_hepatic_sa_origin_report": ALLOW_HEPATIC_SA_ORIGIN_REPORT,
            "allow_cha_sa_origin_report": ALLOW_CHA_SA_ORIGIN_REPORT,
            "cha_sa_advantage_mm": CHA_SA_ADVANTAGE_MM,
            "cha_sma_high_dist_mm": CHA_SMA_HIGH_DIST_MM,
            "cha_sma_suspect_dist_mm": CHA_SMA_SUSPECT_DIST_MM,
            "cha_sma_min_margin_mm": CHA_SMA_MIN_MARGIN_MM,
            "cha_sma_max_angle_deg": CHA_SMA_MAX_ANGLE_DEG,
            "cha_sma_min_support_points": CHA_SMA_MIN_SUPPORT_POINTS,
            "cha_sma_sample_count": CHA_SMA_SAMPLE_COUNT,
            "min_child_voxels": MIN_CHILD_VOXELS,
            "min_parent_voxels": MIN_PARENT_VOXELS,
            "mode": _variant_mode(),
            "skip_mask_distance": _skip_mask_distance(),
            "max_query_points": MAX_QUERY_POINTS,
            "max_pca_points": MAX_PCA_POINTS,
        },
    }
