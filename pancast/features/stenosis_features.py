import heapq
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.ndimage import map_coordinates

MILD_STENOSIS_TH = 0.40
STENOSIS_TH = 0.80
OCCLUSION_TH = 0.95
FAST_SKIP_DIST_MM = 12.0
ROI_MARGIN = 24
PLANE_SAMPLE_STRIDE = 2


def _to_binary(mask_arr):
    return (mask_arr > 0).astype(np.uint8)


def _largest_connected_component(mask_arr):
    mask = _to_binary(mask_arr)
    if mask.sum() == 0:
        return mask
    labeled, num = ndimage.label(mask)
    if num <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    lab = int(np.argmax(counts))
    return (labeled == lab).astype(np.uint8)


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
    m = ((mask1 > 0) | (mask2 > 0)).astype(np.uint8)
    return _get_bbox(m, margin=margin)


def _crop_with_bbox(arr, bbox):
    if arr is None or bbox is None:
        return arr
    return arr[bbox]


def _contact_slice_indices(vessel_mask, tumor_mask):
    vessel = _to_binary(vessel_mask)
    tumor = _to_binary(tumor_mask)
    contact_z = []
    for z in range(vessel.shape[0]):
        v2d = vessel[z]
        t2d = tumor[z]
        if v2d.sum() == 0:
            continue
        v_dil = ndimage.binary_dilation(v2d, iterations=2)
        overlap = int(np.logical_and(v_dil, t2d).sum())
        if overlap > 0:
            contact_z.append(z)
    return contact_z


def _skeletonize_3d(mask_arr):
    mask = _largest_connected_component(mask_arr).astype(np.uint8)
    if mask.sum() == 0:
        return mask
    img = sitk.GetImageFromArray(mask)
    skel = sitk.BinaryThinning(img)
    skel_arr = sitk.GetArrayFromImage(skel)
    return (skel_arr > 0).astype(np.uint8)


def _build_graph_from_points(points, spacing_xyz):
    if len(points) == 0:
        return {}
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)
    point_to_idx = {tuple(p): i for i, p in enumerate(points.tolist())}
    graph = {i: [] for i in range(len(points))}
    offsets = []
    for dz in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                offsets.append((dz, dy, dx))
    for i, p in enumerate(points):
        pz, py, px = int(p[0]), int(p[1]), int(p[2])
        for dz, dy, dx in offsets:
            q = (pz + dz, py + dy, px + dx)
            j = point_to_idx.get(q, None)
            if j is None:
                continue
            delta = np.array([dz, dy, dx], dtype=float) * spacing_zyx
            dist_mm = float(np.linalg.norm(delta))
            graph[i].append((j, dist_mm))
    return graph


def _dijkstra_farthest(graph, start):
    dist = {k: np.inf for k in graph}
    prev = {k: None for k in graph}
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    farthest = max(dist, key=lambda k: dist[k] if np.isfinite(dist[k]) else -1)
    return farthest, dist, prev


def _reconstruct_path(prev, end_idx):
    path = []
    cur = end_idx
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def _order_centerline_points(mask_arr, spacing_xyz):
    skel = _skeletonize_3d(mask_arr)
    pts = np.argwhere(skel > 0)
    if len(pts) == 0:
        return None, None
    graph = _build_graph_from_points(pts, spacing_xyz)
    if len(graph) == 0:
        return None, None
    a, _, _ = _dijkstra_farthest(graph, 0)
    b, _, prev = _dijkstra_farthest(graph, a)
    path_ids = _reconstruct_path(prev, b)
    ordered_idx = pts[path_ids].astype(float)
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)
    ordered_phys = ordered_idx * spacing_zyx[None, :]
    return ordered_idx, ordered_phys


def _smooth_phys_points(points_phys, win=5):
    if points_phys is None or len(points_phys) < 3:
        return points_phys
    out = points_phys.copy()
    half = win // 2
    for i in range(len(points_phys)):
        l = max(0, i - half)
        r = min(len(points_phys), i + half + 1)
        out[i] = points_phys[l:r].mean(axis=0)
    return out


def _compute_cumdist(points_phys):
    if points_phys is None or len(points_phys) == 0:
        return None
    cum = np.zeros(len(points_phys), dtype=float)
    for i in range(1, len(points_phys)):
        cum[i] = cum[i - 1] + np.linalg.norm(points_phys[i] - points_phys[i - 1])
    return cum


def _point_tangent(points_phys, i, k=2):
    n = len(points_phys)
    i0 = max(0, i - k)
    i1 = min(n - 1, i + k)
    vec = points_phys[i1] - points_phys[i0]
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return None
    return vec / norm


def _make_plane_basis_from_tangent(tangent_zyx):
    t = tangent_zyx / (np.linalg.norm(tangent_zyx) + 1e-8)
    ref1 = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(np.dot(t, ref1)) > 0.9:
        ref1 = np.array([0.0, 1.0, 0.0], dtype=float)
    u = np.cross(t, ref1)
    u_norm = np.linalg.norm(u)
    if u_norm < 1e-6:
        ref1 = np.array([0.0, 0.0, 1.0], dtype=float)
        u = np.cross(t, ref1)
        u_norm = np.linalg.norm(u)
        if u_norm < 1e-6:
            return None, None
    u = u / u_norm
    v = np.cross(t, u)
    v = v / (np.linalg.norm(v) + 1e-8)
    return u, v


def _sample_plane_area(mask_arr, center_idx_zyx, tangent_phys_zyx, spacing_xyz,
                       plane_half_width_mm=8.0, plane_step_mm=0.5):
    if tangent_phys_zyx is None:
        return None
    basis = _make_plane_basis_from_tangent(tangent_phys_zyx)
    if basis[0] is None:
        return None
    u, v = basis
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)
    center_phys = center_idx_zyx * spacing_zyx
    coords = np.arange(-plane_half_width_mm, plane_half_width_mm + 1e-6, plane_step_mm, dtype=float)
    uu, vv = np.meshgrid(coords, coords, indexing="ij")
    pts_phys = center_phys[None, None, :] + uu[..., None] * u[None, None, :] + vv[..., None] * v[None, None, :]
    pts_idx = pts_phys / spacing_zyx[None, None, :]
    sample = map_coordinates(
        _to_binary(mask_arr).astype(float),
        [pts_idx[..., 0], pts_idx[..., 1], pts_idx[..., 2]],
        order=0,
        mode="constant",
        cval=0.0
    )
    return float((sample > 0.5).sum() * (plane_step_mm ** 2))


def _tumor_distance_map_mm(tumor_mask, spacing_xyz):
    tumor = _to_binary(tumor_mask)
    sampling_zyx = [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]]
    return ndimage.distance_transform_edt(1 - tumor, sampling=sampling_zyx)


def _contact_centerline_indices(path_idx_zyx, path_phys_zyx, tumor_mask, spacing_xyz,
                                contact_mm=2.5, expand_mm=4.0):
    if path_idx_zyx is None or len(path_idx_zyx) == 0:
        return []
    dt = _tumor_distance_map_mm(tumor_mask, spacing_xyz)
    raw_contact = []
    for i, p in enumerate(path_idx_zyx):
        z, y, x = np.round(p).astype(int)
        if z < 0 or y < 0 or x < 0 or z >= dt.shape[0] or y >= dt.shape[1] or x >= dt.shape[2]:
            continue
        if dt[z, y, x] <= contact_mm:
            raw_contact.append(i)
    if len(raw_contact) == 0:
        return []
    cum = _compute_cumdist(path_phys_zyx)
    keep = set()
    for i in raw_contact:
        d0 = cum[i]
        for j in range(len(cum)):
            if abs(cum[j] - d0) <= expand_mm:
                keep.add(j)
    return sorted(keep)


def _reference_indices(path_phys_zyx, contact_ids, guard_mm=6.0):
    if path_phys_zyx is None or len(path_phys_zyx) == 0:
        return []
    if len(contact_ids) == 0:
        return list(range(len(path_phys_zyx)))
    cum = _compute_cumdist(path_phys_zyx)
    contact_d = [cum[i] for i in contact_ids]
    ref_ids = []
    for i, di in enumerate(cum):
        if all(abs(di - dc) > guard_mm for dc in contact_d):
            ref_ids.append(i)
    return ref_ids


def _robust_reference_area_from_centerline(areas_mm2, ref_ids):
    vals = [areas_mm2[i] for i in ref_ids if areas_mm2[i] is not None and areas_mm2[i] > 1e-6]
    if len(vals) == 0:
        vals = [a for a in areas_mm2 if a is not None and a > 1e-6]
    if len(vals) == 0:
        return None
    vals = np.array(vals, dtype=float)
    if len(vals) < 3:
        return float(np.max(vals))
    q = np.percentile(vals, 70)
    top = vals[vals >= q]
    if len(top) == 0:
        top = vals
    return float(np.median(top))


def _min_contact_area_from_centerline(areas_mm2, contact_ids):
    vals, idxs = [], []
    for i in contact_ids:
        a = areas_mm2[i]
        if a is None:
            continue
        vals.append(a)
        idxs.append(i)
    if len(vals) == 0:
        return None, None
    vals = np.array(vals, dtype=float)
    m = int(np.argmin(vals))
    return idxs[m], float(vals[m])


def _compute_centerline_plane_areas(vessel_mask, spacing_xyz):
    path_idx, path_phys = _order_centerline_points(vessel_mask, spacing_xyz)
    if path_idx is None or len(path_idx) < 5:
        return None, None, None

    path_phys_smooth = _smooth_phys_points(path_phys, win=5)
    areas_mm2 = [None] * len(path_idx)

    sampled_ids = list(range(0, len(path_idx), PLANE_SAMPLE_STRIDE))
    if sampled_ids[-1] != len(path_idx) - 1:
        sampled_ids.append(len(path_idx) - 1)

    sampled_results = {}
    for i in sampled_ids:
        tangent = _point_tangent(path_phys_smooth, i, k=2)
        sampled_results[i] = _sample_plane_area(
            mask_arr=vessel_mask,
            center_idx_zyx=path_idx[i],
            tangent_phys_zyx=tangent,
            spacing_xyz=spacing_xyz,
            plane_half_width_mm=8.0,
            plane_step_mm=0.5
        )

    for i in range(len(path_idx)):
        nearest_id = min(sampled_ids, key=lambda j: abs(j - i))
        areas_mm2[i] = sampled_results[nearest_id]

    return path_idx, path_phys_smooth, areas_mm2


def _stenosis_grade_from_ratio(ratio):
    if ratio is None:
        return "未知"
    if ratio >= OCCLUSION_TH:
        return "闭塞"
    elif ratio >= STENOSIS_TH:
        return "狭窄"
    elif ratio >= MILD_STENOSIS_TH:
        return "轻度狭窄"
    else:
        return "无明显狭窄"


def _compute_stenosis_ratio_centerline(vessel_mask, tumor_mask, spacing_xyz, only_if_contact=True, min_distance_mm=None):
    contact_z_list = _contact_slice_indices(vessel_mask, tumor_mask)

    if min_distance_mm is not None and min_distance_mm > FAST_SKIP_DIST_MM:
        return {
            "stenosis_ratio": None,
            "stenosis_grade": "未知",
            "stenosis_assessable": False,
            "stenosis_reason": "fast_skip_by_distance",
            "contact_z_list": None,
            "contact_slice_z": None,
            "ref_area": None,
            "contact_area": None,
            "centerline_len": None,
            "contact_centerline_indices": None,
            "method": "centerline_orthogonal_plane"
        }

    if only_if_contact and len(contact_z_list) == 0:
        return {
            "stenosis_ratio": None,
            "stenosis_grade": "未知",
            "stenosis_assessable": False,
            "stenosis_reason": "no_contact",
            "contact_z_list": None,
            "contact_slice_z": None,
            "ref_area": None,
            "contact_area": None,
            "centerline_len": None,
            "contact_centerline_indices": None,
            "method": "centerline_orthogonal_plane"
        }

    vessel = _largest_connected_component(vessel_mask)
    tumor = _to_binary(tumor_mask)
    if vessel.sum() == 0 or tumor.sum() == 0:
        return {
            "stenosis_ratio": None,
            "stenosis_grade": "未知",
            "stenosis_assessable": False,
            "stenosis_reason": "empty_mask",
            "contact_z_list": contact_z_list,
            "contact_slice_z": None,
            "ref_area": None,
            "contact_area": None,
            "centerline_len": None,
            "contact_centerline_indices": None,
            "method": "centerline_orthogonal_plane"
        }

    bbox = _get_union_bbox(tumor, vessel, margin=ROI_MARGIN)
    vessel = _crop_with_bbox(vessel, bbox)
    tumor = _crop_with_bbox(tumor, bbox)

    path_idx, path_phys, areas_mm2 = _compute_centerline_plane_areas(vessel, spacing_xyz)
    if path_idx is None or areas_mm2 is None:
        return {
            "stenosis_ratio": None,
            "stenosis_grade": "未知",
            "stenosis_assessable": False,
            "stenosis_reason": "centerline_failed",
            "contact_z_list": contact_z_list,
            "contact_slice_z": None,
            "ref_area": None,
            "contact_area": None,
            "centerline_len": None,
            "contact_centerline_indices": None,
            "method": "centerline_orthogonal_plane"
        }

    contact_ids = _contact_centerline_indices(path_idx, path_phys, tumor, spacing_xyz, 2.5, 4.0)
    if len(contact_ids) == 0:
        return {
            "stenosis_ratio": None,
            "stenosis_grade": "未知",
            "stenosis_assessable": False,
            "stenosis_reason": "no_contact_on_centerline",
            "contact_z_list": contact_z_list,
            "contact_slice_z": None,
            "ref_area": None,
            "contact_area": None,
            "centerline_len": int(len(path_idx)),
            "contact_centerline_indices": [],
            "method": "centerline_orthogonal_plane"
        }

    ref_ids = _reference_indices(path_phys, contact_ids, guard_mm=6.0)
    ref_area = _robust_reference_area_from_centerline(areas_mm2, ref_ids)
    min_contact_idx, contact_area = _min_contact_area_from_centerline(areas_mm2, contact_ids)

    if ref_area is None or contact_area is None or ref_area <= 1e-6:
        return {
            "stenosis_ratio": None,
            "stenosis_grade": "未知",
            "stenosis_assessable": False,
            "stenosis_reason": "invalid_reference",
            "contact_z_list": [int(z) for z in contact_z_list],
            "contact_slice_z": None if min_contact_idx is None else int(round(path_idx[min_contact_idx][0])),
            "ref_area": None if ref_area is None else round(ref_area, 2),
            "contact_area": None if contact_area is None else round(contact_area, 2),
            "centerline_len": int(len(path_idx)),
            "contact_centerline_indices": [int(i) for i in contact_ids],
            "method": "centerline_orthogonal_plane"
        }

    ratio = 1.0 - (contact_area / ref_area)
    ratio = max(0.0, min(1.0, float(ratio)))
    return {
        "stenosis_ratio": round(ratio, 4),
        "stenosis_grade": _stenosis_grade_from_ratio(ratio),
        "stenosis_assessable": True,
        "stenosis_reason": "ok",
        "contact_z_list": [int(z) for z in contact_z_list],
        "contact_slice_z": int(round(path_idx[min_contact_idx][0])),
        "ref_area": round(ref_area, 2),
        "contact_area": round(contact_area, 2),
        "centerline_len": int(len(path_idx)),
        "contact_centerline_indices": [int(i) for i in contact_ids],
        "method": "centerline_orthogonal_plane"
    }


def extract_stenosis_features(case_data, vessel_features):
    result = {"artery": {}, "vein": {}}

    if "tumor" in case_data["masks_A"] and case_data["image_A"] is not None:
        tumor_a = case_data["masks_A"]["tumor"]["array"]
        spacing_a = case_data["image_A"]["spacing"]
        for vessel_name in ["SMA", "CA", "CHA", "SA"]:
            vessel_item = case_data["arteries"].get(vessel_name, None)
            base_feat = vessel_features["artery"].get(vessel_name, {})
            min_d = base_feat.get("min_distance_mm", None)

            if vessel_item is None:
                result["artery"][vessel_name] = {
                    "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                    "stenosis_reason": "missing_vessel", "contact_z_list": None, "contact_slice_z": None,
                    "ref_area": None, "contact_area": None, "centerline_len": None,
                    "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
                }
                continue

            if not base_feat.get("contact", False) and (min_d is not None and min_d > FAST_SKIP_DIST_MM):
                result["artery"][vessel_name] = {
                    "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                    "stenosis_reason": "fast_skip_by_distance", "contact_z_list": None, "contact_slice_z": None,
                    "ref_area": None, "contact_area": None, "centerline_len": None,
                    "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
                }
                continue

            if not base_feat.get("contact", False):
                result["artery"][vessel_name] = {
                    "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                    "stenosis_reason": "no_contact", "contact_z_list": None, "contact_slice_z": None,
                    "ref_area": None, "contact_area": None, "centerline_len": None,
                    "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
                }
                continue

            result["artery"][vessel_name] = _compute_stenosis_ratio_centerline(
                vessel_mask=vessel_item["array"],
                tumor_mask=tumor_a,
                spacing_xyz=spacing_a,
                only_if_contact=True,
                min_distance_mm=min_d
            )
    else:
        for vessel_name in ["SMA", "CA", "CHA", "SA"]:
            result["artery"][vessel_name] = {
                "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                "stenosis_reason": "missing_tumor_or_image", "contact_z_list": None, "contact_slice_z": None,
                "ref_area": None, "contact_area": None, "centerline_len": None,
                "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
            }

    if "tumor" in case_data["masks_V"] and case_data["image_V"] is not None:
        tumor_v = case_data["masks_V"]["tumor"]["array"]
        spacing_v = case_data["image_V"]["spacing"]
        for vessel_name in ["PV", "SMV", "SV", "Confluence"]:
            vessel_item = case_data["veins"].get(vessel_name, None)
            base_feat = vessel_features["vein"].get(vessel_name, {})
            min_d = base_feat.get("min_distance_mm", None)

            if vessel_item is None:
                result["vein"][vessel_name] = {
                    "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                    "stenosis_reason": "missing_vessel", "contact_z_list": None, "contact_slice_z": None,
                    "ref_area": None, "contact_area": None, "centerline_len": None,
                    "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
                }
                continue

            if not base_feat.get("contact", False) and (min_d is not None and min_d > FAST_SKIP_DIST_MM):
                result["vein"][vessel_name] = {
                    "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                    "stenosis_reason": "fast_skip_by_distance", "contact_z_list": None, "contact_slice_z": None,
                    "ref_area": None, "contact_area": None, "centerline_len": None,
                    "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
                }
                continue

            if not base_feat.get("contact", False):
                result["vein"][vessel_name] = {
                    "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                    "stenosis_reason": "no_contact", "contact_z_list": None, "contact_slice_z": None,
                    "ref_area": None, "contact_area": None, "centerline_len": None,
                    "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
                }
                continue

            result["vein"][vessel_name] = _compute_stenosis_ratio_centerline(
                vessel_mask=vessel_item["array"],
                tumor_mask=tumor_v,
                spacing_xyz=spacing_v,
                only_if_contact=True,
                min_distance_mm=min_d
            )
    else:
        for vessel_name in ["PV", "SMV", "SV", "Confluence"]:
            result["vein"][vessel_name] = {
                "stenosis_ratio": None, "stenosis_grade": "未知", "stenosis_assessable": False,
                "stenosis_reason": "missing_tumor_or_image", "contact_z_list": None, "contact_slice_z": None,
                "ref_area": None, "contact_area": None, "centerline_len": None,
                "contact_centerline_indices": None, "method": "centerline_orthogonal_plane"
            }

    return result
