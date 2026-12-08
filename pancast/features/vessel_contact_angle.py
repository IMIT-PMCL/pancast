import heapq
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.ndimage import map_coordinates


ARTERY_VESSELS = ["SMA", "CA", "CHA", "SA"]
VEIN_VESSELS = ["PV", "SMV", "SV", "Confluence"]

FAST_SKIP_DIST_MM = 12.0
ROI_MARGIN = 24

# Tumor and vessels are mutually-exclusive labels of one multiclass volume -> they never share voxels.
# Contact/encasement must be measured by PROXIMITY: a vessel-wall point counts as touched when the
# tumor is within CONTACT_DIST_MM of it. (Old code required voxel overlap, so every angle came out 0.)
CONTACT_DIST_MM = 2.0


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


def _sample_plane(mask_arr, center_idx_zyx, tangent_phys_zyx, spacing_xyz,
                  plane_half_width_mm=10.0, plane_step_mm=0.5):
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
    return (sample > 0.5).astype(np.uint8)


def _tumor_distance_map_mm(tumor_mask, spacing_xyz):
    tumor = _to_binary(tumor_mask)
    sampling_zyx = [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]]
    dt = ndimage.distance_transform_edt(1 - tumor, sampling=sampling_zyx)
    return dt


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


def _get_center_of_mass_2d(mask2d):
    coords = np.argwhere(mask2d > 0)
    if len(coords) == 0:
        return None
    cy, cx = coords.mean(axis=0)
    return float(cy), float(cx)


def _tumor_dist_mm_2d(tumor2d, plane_step_mm):
    """Per-pixel distance (mm) to the nearest tumor pixel on the cross-section plane."""
    tm = _to_binary(tumor2d)
    if tm.sum() == 0:
        return None
    return ndimage.distance_transform_edt(1 - tm, sampling=[plane_step_mm, plane_step_mm])


def _wrap_angle_deg_from_proximity(vessel_region, dt_tumor_mm, contact_mm=CONTACT_DIST_MM):
    """Angular span (deg) of the vessel circumference whose wall is within contact_mm of the tumor.

    Uses proximity (the masks are adjacent, never overlapping). Returns the covered angle =
    360 - largest angular gap between contacted boundary points, measured about the vessel centroid.
    """
    vr = vessel_region > 0
    if vr.sum() == 0 or dt_tumor_mm is None:
        return None

    boundary = np.logical_xor(vr, ndimage.binary_erosion(vr, iterations=1, border_value=0))
    bpts = np.argwhere(boundary)
    if len(bpts) < 2:
        return None

    center = _get_center_of_mass_2d(vr)
    if center is None:
        return None

    bdist = dt_tumor_mm[boundary]           # aligned row-major with bpts
    contact_sel = bdist <= contact_mm
    if int(contact_sel.sum()) < 2:
        return 0.0

    cpts = bpts[contact_sel].astype(float)
    center_arr = np.asarray(center, dtype=float)
    vec = cpts - center_arr[None, :]
    theta = np.degrees(np.arctan2(vec[:, 0], vec[:, 1]))
    theta = (theta + 360.0) % 360.0

    theta_sorted = np.sort(theta)
    gaps = np.diff(np.concatenate([theta_sorted, theta_sorted[:1] + 360.0]))
    largest_gap = float(gaps.max()) if len(gaps) else 360.0
    return max(0.0, 360.0 - largest_gap)


def _compute_angle_on_plane(vessel2d, tumor2d, min_area=10, plane_step_mm=0.5,
                            contact_mm=CONTACT_DIST_MM):
    vessel2d = _to_binary(vessel2d)
    tumor2d = _to_binary(tumor2d)
    if vessel2d.sum() == 0 or tumor2d.sum() == 0:
        return 0.0, "no_contact", 0.0

    dt = _tumor_dist_mm_2d(tumor2d, plane_step_mm)
    labeled, num = ndimage.label(vessel2d > 0)
    best_angle = 0.0
    best_relation = "no_contact"
    best_coverage = 0.0

    for lab in range(1, num + 1):
        region = labeled == lab
        area = int(region.sum())
        if area < min_area:
            continue

        boundary = np.logical_xor(region, ndimage.binary_erosion(region, iterations=1, border_value=0))
        n_boundary = int(boundary.sum())
        if n_boundary < 2:
            continue

        n_contact = int((dt[boundary] <= contact_mm).sum())
        if n_contact == 0:
            continue
        coverage = n_contact / max(n_boundary, 1)

        angle_raw = _wrap_angle_deg_from_proximity(region, dt, contact_mm)
        angle = 0.0 if angle_raw is None else float(angle_raw)

        if angle >= 330.0 or coverage >= 0.95:
            relation = "complete_encasement"
            angle = max(angle, 360.0)
        elif angle >= 180.0:
            relation = "partial_encasement"
        elif angle > 0.0:
            relation = "contact"
        else:
            relation = "minor_contact"

        if angle > best_angle or (angle == best_angle and coverage > best_coverage):
            best_angle = angle
            best_relation = relation
            best_coverage = coverage

    return round(best_angle, 2), best_relation, round(best_coverage, 4)


def _extract_one_vessel_angle_centerline(tumor_mask, vessel_mask, spacing_xyz, min_distance_mm=None):
    empty = {
        "best_slice_z": None,
        "best_centerline_idx": None,
        "max_contact_angle_deg": None,
        "contact_ratio_max": None,
        "all_contact_angles": [],
        "method": "centerline_overlap_plane"
    }
    if tumor_mask is None or vessel_mask is None or spacing_xyz is None:
        return empty

    tumor = _to_binary(tumor_mask)
    vessel = _largest_connected_component(vessel_mask)
    if tumor.sum() == 0 or vessel.sum() == 0:
        return empty

    if min_distance_mm is not None and min_distance_mm > FAST_SKIP_DIST_MM:
        return {
            "best_slice_z": None,
            "best_centerline_idx": None,
            "max_contact_angle_deg": 0.0,
            "contact_ratio_max": 0.0,
            "all_contact_angles": [],
            "method": "fast_skip_by_distance"
        }

    bbox = _get_union_bbox(tumor, vessel, margin=ROI_MARGIN)
    tumor = _crop_with_bbox(tumor, bbox)
    vessel = _crop_with_bbox(vessel, bbox)

    path_idx, path_phys = _order_centerline_points(vessel, spacing_xyz)
    if path_idx is None or len(path_idx) < 5:
        return empty

    path_phys_smooth = _smooth_phys_points(path_phys, win=5)
    contact_ids = _contact_centerline_indices(
        path_idx_zyx=path_idx,
        path_phys_zyx=path_phys_smooth,
        tumor_mask=tumor,
        spacing_xyz=spacing_xyz,
        contact_mm=2.5,
        expand_mm=4.0
    )

    if len(contact_ids) == 0:
        return {
            "best_slice_z": None,
            "best_centerline_idx": None,
            "max_contact_angle_deg": 0.0,
            "contact_ratio_max": 0.0,
            "all_contact_angles": [],
            "method": "centerline_overlap_plane"
        }

    angle_records = []
    for i in contact_ids:
        tangent = _point_tangent(path_phys_smooth, i, k=2)
        vessel_plane = _sample_plane(vessel, path_idx[i], tangent, spacing_xyz, 10.0, 0.5)
        tumor_plane = _sample_plane(tumor, path_idx[i], tangent, spacing_xyz, 10.0, 0.5)
        if vessel_plane is None or tumor_plane is None:
            continue
        angle, relation, overlap_ratio = _compute_angle_on_plane(
            vessel_plane, tumor_plane, plane_step_mm=0.5, contact_mm=CONTACT_DIST_MM)
        angle_records.append({
            "centerline_idx": int(i),
            "z": int(round(path_idx[i][0])),
            "angle_deg": round(angle, 2),
            "relation": relation,
            "overlap_ratio": overlap_ratio
        })

    if len(angle_records) == 0:
        return {
            "best_slice_z": None,
            "best_centerline_idx": None,
            "max_contact_angle_deg": 0.0,
            "contact_ratio_max": 0.0,
            "all_contact_angles": [],
            "method": "centerline_overlap_plane"
        }

    best_item = max(angle_records, key=lambda x: x["angle_deg"])
    best_angle = best_item["angle_deg"]
    return {
        "best_slice_z": best_item["z"],
        "best_centerline_idx": best_item["centerline_idx"],
        "max_contact_angle_deg": round(best_angle, 2),
        "contact_ratio_max": round(best_angle / 360.0, 4),
        "all_contact_angles": angle_records,
        "method": "centerline_overlap_plane"
    }


def extract_vessel_contact_angle_features(case_data, vessel_features=None):
    result = {"artery": {}, "vein": {}}

    tumor_a = case_data["masks_A"]["tumor"]["array"] if "tumor" in case_data["masks_A"] else None
    spacing_a = case_data["image_A"]["spacing"] if case_data["image_A"] is not None else None

    for vessel_name in ARTERY_VESSELS:
        vessel_item = case_data["arteries"].get(vessel_name, None)
        vessel_arr = vessel_item["array"] if vessel_item is not None else None
        vf = (vessel_features or {}).get("artery", {}).get(vessel_name, {})
        min_d = vf.get("min_distance_mm", None)
        contact_flag = vf.get("contact", None)

        if spacing_a is None:
            result["artery"][vessel_name] = {
                "best_slice_z": None, "best_centerline_idx": None,
                "max_contact_angle_deg": None, "contact_ratio_max": None,
                "all_contact_angles": [], "method": "centerline_overlap_plane"
            }
            continue

        if contact_flag is False and (min_d is not None and min_d > FAST_SKIP_DIST_MM):
            result["artery"][vessel_name] = {
                "best_slice_z": None,
                "best_centerline_idx": None,
                "max_contact_angle_deg": 0.0,
                "contact_ratio_max": 0.0,
                "all_contact_angles": [],
                "method": "fast_skip_by_distance"
            }
            continue

        result["artery"][vessel_name] = _extract_one_vessel_angle_centerline(
            tumor_mask=tumor_a,
            vessel_mask=vessel_arr,
            spacing_xyz=spacing_a,
            min_distance_mm=min_d
        )

    tumor_v = case_data["masks_V"]["tumor"]["array"] if "tumor" in case_data["masks_V"] else None
    spacing_v = case_data["image_V"]["spacing"] if case_data["image_V"] is not None else None

    for vessel_name in VEIN_VESSELS:
        vessel_item = case_data["veins"].get(vessel_name, None)
        vessel_arr = vessel_item["array"] if vessel_item is not None else None
        vf = (vessel_features or {}).get("vein", {}).get(vessel_name, {})
        min_d = vf.get("min_distance_mm", None)
        contact_flag = vf.get("contact", None)

        if spacing_v is None:
            result["vein"][vessel_name] = {
                "best_slice_z": None, "best_centerline_idx": None,
                "max_contact_angle_deg": None, "contact_ratio_max": None,
                "all_contact_angles": [], "method": "centerline_overlap_plane"
            }
            continue

        if contact_flag is False and (min_d is not None and min_d > FAST_SKIP_DIST_MM):
            result["vein"][vessel_name] = {
                "best_slice_z": None,
                "best_centerline_idx": None,
                "max_contact_angle_deg": 0.0,
                "contact_ratio_max": 0.0,
                "all_contact_angles": [],
                "method": "fast_skip_by_distance"
            }
            continue

        result["vein"][vessel_name] = _extract_one_vessel_angle_centerline(
            tumor_mask=tumor_v,
            vessel_mask=vessel_arr,
            spacing_xyz=spacing_v,
            min_distance_mm=min_d
        )

    return result
