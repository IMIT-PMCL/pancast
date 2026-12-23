"""Curved Planar Reformation (CPR / 曲面重建) for peripancreatic vessels.

Mirrors coronary-CTA CPR post-processing: resample the CT along a vessel centerline and render
the vessel in GRAYSCALE anatomical context, auto-navigated to the tumor-contact level.

Two reformation modes (Kanitsar et al., "CPR - Curved Planar Reformation", IEEE Vis 2002):
  * ``straight``  - straightened CPR: rows = arc length, columns = a cutting line through each
                    centerline point in the parallel-transport frame, rotated by theta.
  * ``stretched`` - stretched CPR: the ruled surface swept by a fixed in-plane vector v(theta)
                    through every centerline point; rows = arc length, columns = lateral position,
                    so the vessel keeps its visible curvature without overlapping itself.
                    (Replaces the old scatter-interpolated "curved" mode; ``mode=curved`` maps here.)
Both support a thin-slab MIP across the surface normal (``slab_mm``), a tumor overlay (fill +
contour), an optional vessel-mask contour, and a per-point cross-section view used by the viewer's
inset (``render_vessel_cross_section``).

Performance notes: all sampling goes through _SubVolume, which slices only the bounding box of
the requested coordinates. The centerline, contact meta and PNG renders are cached in memory (lru)
and on disk under <workspace>/cache/cpr/ so renders can be pre-built (prewarm_vessel_cpr).

This module is self-contained on purpose: the centerline / contact-angle geometry from
pancast/features/vessel_contact_angle.py is mirrored here so the CPR renderer can run without the
full reporting pipeline. Keep any future fixes to that geometry in sync between the two copies.

Caching follows the exact convention used in ``viewer_utils.py``: lru_cache keyed on
``(path, path.stat().st_mtime_ns, ...)`` so edits to a mask/image on disk automatically bust the
render cache. Disk cache files carry the same mtimes in their names.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.ndimage import map_coordinates

try:  # package import (python -m) or flat import (scripts run from pancast/)
    from .viewer_io import (  # type: ignore
        DEFAULT_WL,
        DEFAULT_WW,
        _load_volume,
        _normalize_slice,
        _png_bytes_from_gray,
        _png_bytes_from_rgba,
        _volume_cache_root,
    )
except ImportError:
    from visualization.viewer_io import (  # type: ignore
        DEFAULT_WL,
        DEFAULT_WW,
        _load_volume,
        _normalize_slice,
        _png_bytes_from_gray,
        _png_bytes_from_rgba,
        _volume_cache_root,
    )

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()

# Vessels the CPR panel can reformat, grouped by the phase whose image grid their masks live on.
ARTERY_VESSELS = ["SMA", "CA", "CHA", "SA", "LHA", "RHA", "aorta"]
VEIN_VESSELS = ["PV", "SMV", "SV", "Confluence", "inferior_vena_cava"]
# Default set the prewarm job pre-renders (the clinically relevant peripancreatic vessels).
PREWARM_VESSELS = ["SMA", "CA", "CHA", "SA", "PV", "SMV", "SV", "Confluence"]

# Angio-style display defaults (distinct from the abdominal soft-tissue default used elsewhere in
# the viewer) so the vessel wall / lumen contrast reads like a real CPR.
ARTERY_DEFAULT_WL = 300.0
ARTERY_DEFAULT_WW = 800.0
VEIN_DEFAULT_WL = 100.0
VEIN_DEFAULT_WW = 400.0
SOFT_TISSUE_WL = float(DEFAULT_WL)
SOFT_TISSUE_WW = float(DEFAULT_WW)

CONTACT_DIST_MM = 2.0
FAST_SKIP_DIST_MM = 12.0
ROI_MARGIN = 24

CPR_CACHE_VERSION = 4          # bump to invalidate every on-disk CPR cache file
CPR_STEP_MM = 0.3              # isotropic sampling step (mm/px) of the rendered CPR image
CPR_DEFAULT_HALF_WIDTH_MM = 30.0
CPR_MAX_WIDTH_MM = 180.0       # stretched mode: cap on image width (lateral wander + margins)
CPR_DEFAULT_SLAB_MM = 3.0      # thin-slab MIP across the surface normal (0 = single surface)
CPR_MAX_SLAB_MM = 10.0
# Contact locator candidates: True = tumour within CONTACT of the vessel WALL (radius-aware);
# False = the report pipeline's rule (tumour within 2.5 mm of the centerline voxel). The per-plane
# angle rule is identical either way. Env override for A/B: REPORT_CPR_RADIUS_AWARE=0|1.
CPR_RADIUS_AWARE_CONTACT = os.environ.get('REPORT_CPR_RADIUS_AWARE', '0').strip().lower() not in {'0', 'false', 'no'}
CPR_BACKGROUND_HU = -1024.0    # air/background fill value outside the volume
SECTION_DEFAULT_SIZE_MM = 40.0
SECTION_STEP_MM = 0.25
CPR_EXTEND_MM = 15.0           # reformation runs this far past each vessel end (tumour at an origin/end stays visible)
CPR_FOCUS_LOCAL_MM = 25.0      # tumour points within this radius of the focus point steer theta / width
CPR_AUTO_MAX_HALF_WIDTH_MM = 70.0

# Overlay colours (RGB).
TUMOR_RGB = (255, 64, 64)
VESSEL_RGB = (90, 220, 255)
CUT_LINE_RGB = (250, 204, 21)


# ---------------------------------------------------------------------------
# Ported geometry (see pancast/features/vessel_contact_angle.py)
# ---------------------------------------------------------------------------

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

    import SimpleITK as sitk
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
                                contact_mm=2.5, expand_mm=4.0, local_radius_mm=None):
    """Candidate centerline indices near the tumour. Report geometry: tumour distance at the
    centerline voxel <= contact_mm. CPR option (``local_radius_mm`` given): the threshold is
    contact_mm + the vessel's own radius at that point, i.e. "tumour within contact_mm of the
    vessel WALL" — the report rule only fires for thin vessels or when the tumour mask penetrates
    the lumen (CPR_RADIUS_AWARE_CONTACT)."""
    if path_idx_zyx is None or len(path_idx_zyx) == 0:
        return []

    dt = _tumor_distance_map_mm(tumor_mask, spacing_xyz)

    raw_contact = []
    for i, p in enumerate(path_idx_zyx):
        z, y, x = np.round(p).astype(int)
        if z < 0 or y < 0 or x < 0 or z >= dt.shape[0] or y >= dt.shape[1] or x >= dt.shape[2]:
            continue
        thr = contact_mm
        if local_radius_mm is not None:
            thr = contact_mm + float(local_radius_mm[i])
        if dt[z, y, x] <= thr:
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
    """Angular span (deg) of the vessel circumference whose wall is within contact_mm of the tumor."""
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

    bdist = dt_tumor_mm[boundary]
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



def _extract_one_vessel_angle_centerline(tumor_mask, vessel_mask, spacing_xyz, min_distance_mm=None,
                                         radius_aware=False):
    """Ported contact-angle search along the (bbox-local) skeleton centerline. Same geometry as
    reporting pipeline; the masks are cropped to the tumor+vessel union bbox BEFORE the
    connected-component / skeleton passes (they are ~650 MB np.memmaps on the full CT grid), and the
    result also carries the FULL-GRID index of the best point and of every scored point so callers
    no longer need a second skeletonization to locate them."""
    empty = {
        "best_slice_z": None,
        "best_centerline_idx": None,
        "max_contact_angle_deg": None,
        "contact_ratio_max": None,
        "all_contact_angles": [],
        "best_point_idx_full": None,
        "records_points_idx_full": [],
        "method": "centerline_overlap_plane"
    }
    if tumor_mask is None or vessel_mask is None or spacing_xyz is None:
        return empty

    tumor_bbox = _get_bbox(tumor_mask, margin=ROI_MARGIN)
    vessel_bbox = _get_bbox(vessel_mask, margin=ROI_MARGIN)
    if tumor_bbox is None or vessel_bbox is None:
        return empty

    if min_distance_mm is not None and min_distance_mm > FAST_SKIP_DIST_MM:
        return {
            **empty,
            "max_contact_angle_deg": 0.0,
            "contact_ratio_max": 0.0,
            "method": "fast_skip_by_distance"
        }

    # Union of the two bboxes (each already padded by ROI_MARGIN) == the original
    # _get_union_bbox(tumor, vessel_lcc, ROI_MARGIN) up to the stray non-LCC vessel voxels, which
    # only ever enlarge the crop.
    bbox = tuple(
        slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(tumor_bbox, vessel_bbox)
    )
    tumor = _to_binary(np.asarray(tumor_mask[bbox]))
    vessel = _largest_connected_component(np.asarray(vessel_mask[bbox]))
    if tumor.sum() == 0 or vessel.sum() == 0:
        return empty
    mins = np.array([s.start for s in bbox], dtype=float)

    path_idx, path_phys = _order_centerline_points(vessel, spacing_xyz)
    if path_idx is None or len(path_idx) < 5:
        return empty

    path_phys_smooth = _smooth_phys_points(path_phys, win=5)
    local_radius = None
    if radius_aware:
        vdt = ndimage.distance_transform_edt(vessel, sampling=[spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]])
        pi = np.clip(np.round(path_idx).astype(int), 0, np.array(vessel.shape) - 1)
        local_radius = vdt[pi[:, 0], pi[:, 1], pi[:, 2]]
    contact_ids = _contact_centerline_indices(
        path_idx_zyx=path_idx,
        path_phys_zyx=path_phys_smooth,
        tumor_mask=tumor,
        spacing_xyz=spacing_xyz,
        contact_mm=2.5,
        expand_mm=4.0,
        local_radius_mm=local_radius,
    )

    if len(contact_ids) == 0:
        return {
            **empty,
            "max_contact_angle_deg": 0.0,
            "contact_ratio_max": 0.0,
        }

    angle_records = []
    record_points = []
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
            "z": int(round(path_idx[i][0] + mins[0])),
            "angle_deg": round(angle, 2),
            "relation": relation,
            "overlap_ratio": overlap_ratio
        })
        record_points.append((np.asarray(path_idx[i], dtype=float) + mins).tolist())

    if len(angle_records) == 0:
        return {
            **empty,
            "max_contact_angle_deg": 0.0,
            "contact_ratio_max": 0.0,
        }

    best_pos = int(max(range(len(angle_records)), key=lambda k: angle_records[k]["angle_deg"]))
    best_item = angle_records[best_pos]
    best_angle = best_item["angle_deg"]
    return {
        "best_slice_z": best_item["z"],
        "best_centerline_idx": best_item["centerline_idx"],
        "max_contact_angle_deg": round(best_angle, 2),
        "contact_ratio_max": round(best_angle / 360.0, 4),
        "all_contact_angles": angle_records,
        "best_point_idx_full": record_points[best_pos],
        "records_points_idx_full": record_points,
        "method": "centerline_overlap_plane"
    }


# ---------------------------------------------------------------------------
# Disk cache helpers (shared by interactive rendering and prewarm)
# ---------------------------------------------------------------------------

def _cpr_cache_dir(vessel_mask_path: Path) -> Path:
    """<workspace>/cache/cpr/ next to the viewer's <workspace>/cache/volume/."""
    return _volume_cache_root(Path(vessel_mask_path)).parent / 'cpr'


def _cache_key(*parts: Any) -> str:
    raw = '|'.join(str(p) for p in parts)
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _disk_read_bytes(path: Path) -> bytes | None:
    try:
        if path.exists():
            return path.read_bytes()
    except Exception:
        logger.debug('cpr cache read failed: %s', path, exc_info=True)
    return None


def _disk_write_bytes(path: Path, data: bytes) -> None:
    try:
        _atomic_write_bytes(path, data)
    except Exception:
        logger.debug('cpr cache write failed: %s', path, exc_info=True)


# ---------------------------------------------------------------------------
# Centerline
# ---------------------------------------------------------------------------

def _empty_centerline(reason: str) -> dict[str, Any]:
    return {
        'ok': False,
        'reason': reason,
        'points_idx': None,
        'points_phys': None,
        'tangents': None,
        'u': None,
        'v': None,
        'cum_mm': None,
        'layout': 'portrait',
        'ds_mm': 0.0,
    }


def _smooth_resampled(points_phys: np.ndarray, smooth_mm: float, ds_mm: float) -> np.ndarray:
    """Smooth a uniformly-arc-length-resampled polyline. Prefers a cubic B-spline fit; falls back
    to a boxcar moving average (ported `_smooth_phys_points`) if the spline fit fails or degenerates
    (e.g. too few points, coincident points)."""
    n = len(points_phys)
    if n < 4:
        return points_phys
    try:
        from scipy.interpolate import splprep, splev
        s_val = max(float(smooth_mm), 1e-3) * n
        tck, _u = splprep([points_phys[:, k] for k in range(3)], s=s_val, k=min(3, n - 1))
        smoothed = np.array(splev(np.linspace(0.0, 1.0, n), tck)).T
        if smoothed.shape == points_phys.shape and np.all(np.isfinite(smoothed)):
            return smoothed
    except Exception:
        logger.debug('spline smoothing failed, falling back to boxcar', exc_info=True)

    win = max(3, int(round(smooth_mm / max(ds_mm, 1e-3))))
    if win % 2 == 0:
        win += 1
    return _smooth_phys_points(points_phys.copy(), win=win)


def _resample_uniform(points_phys: np.ndarray, ds_mm: float) -> tuple[np.ndarray, np.ndarray]:
    # Drop zero-length segments first: np.interp needs strictly increasing arc length.
    if len(points_phys) > 1:
        seg = np.linalg.norm(np.diff(points_phys, axis=0), axis=1)
        keep = np.concatenate([[True], seg > 1e-6])
        points_phys = points_phys[keep]
    cum = _compute_cumdist(points_phys)
    total = float(cum[-1])
    n_samples = max(5, int(total / ds_mm) + 1)
    target = np.linspace(0.0, total, n_samples)
    res = np.stack([np.interp(target, cum, points_phys[:, k]) for k in range(3)], axis=1)
    return res, target


def _tangents_of(points_phys: np.ndarray) -> np.ndarray:
    n = len(points_phys)
    tangents = np.zeros_like(points_phys)
    for i in range(n):
        i0 = max(0, i - 1)
        i1 = min(n - 1, i + 1)
        v = points_phys[i1] - points_phys[i0]
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            tangents[i] = v / norm
        else:
            tangents[i] = tangents[i - 1] if i > 0 else np.array([1.0, 0.0, 0.0])
    return tangents


def _transport_frames(tangents: np.ndarray) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Rotation-minimising (parallel transport) frame along the curve: no twist between rows."""
    u0, v0 = _make_plane_basis_from_tangent(tangents[0])
    if u0 is None:
        return None, None
    us = [u0]
    vs = [v0]
    for i in range(1, len(tangents)):
        t = tangents[i]
        u_prev = us[-1]
        u_i = u_prev - np.dot(u_prev, t) * t
        norm = np.linalg.norm(u_i)
        u_i = (u_i / norm) if norm > 1e-6 else u_prev
        v_i = np.cross(t, u_i)
        vnorm = np.linalg.norm(v_i)
        v_i = (v_i / vnorm) if vnorm > 1e-6 else vs[-1]
        us.append(u_i)
        vs.append(v_i)
    return np.array(us), np.array(vs)


def _recenter_in_lumen(points_phys: np.ndarray, mask_crop: np.ndarray, crop_origin_idx: np.ndarray,
                       spacing_zyx: np.ndarray, radius_mm: float = 6.0, step_mm: float = 0.5,
                       iters: int = 2, max_shift_mm: float = 4.0) -> np.ndarray:
    """Pull every centerline point to the centroid of the vessel cross-section around it.

    Skeleton voxels of a thick, blobby nnU-Net mask sit off the lumen axis, which shows up in the
    CPR as a wobbling / partially cut vessel. Sampling the mask on the local cross-section plane and
    moving to the centroid of the component under the point re-centres the path in the lumen.
    Shifts are capped so a mis-labelled neighbour cannot drag the path out of the vessel."""
    pts = points_phys.astype(float).copy()
    n = len(pts)
    if n < 3 or mask_crop.size == 0:
        return pts
    coords = np.arange(-radius_mm, radius_mm + 1e-6, step_mm)
    k = len(coords)
    c = k // 2
    uu, vv = np.meshgrid(coords, coords, indexing='ij')
    mask_f = (np.asarray(mask_crop) > 0).astype(np.float32)
    origin = np.asarray(crop_origin_idx, dtype=float)
    max_px2 = (2.0 / step_mm) ** 2
    for _ in range(max(1, iters)):
        tangents = _tangents_of(pts)
        us, vs = _transport_frames(tangents)
        if us is None:
            return pts
        planes = (pts[:, None, None, :]
                  + uu[None, :, :, None] * us[:, None, None, :]
                  + vv[None, :, :, None] * vs[:, None, None, :])
        idx = planes / spacing_zyx - origin
        flat = idx.reshape(-1, 3)
        samp = map_coordinates(mask_f, [flat[:, 0], flat[:, 1], flat[:, 2]], order=0,
                               mode='constant', cval=0.0).reshape(n, k, k)
        for i in range(n):
            plane = samp[i] > 0.5
            if not plane.any():
                continue
            lab, num = ndimage.label(plane)
            l0 = int(lab[c, c])
            if l0 == 0:
                ys, xs = np.nonzero(lab)
                d2 = (ys - c) ** 2 + (xs - c) ** 2
                j = int(np.argmin(d2))
                if d2[j] > max_px2:
                    continue
                l0 = int(lab[ys[j], xs[j]])
            region = lab == l0
            cy, cx = ndimage.center_of_mass(region)
            du = (float(cy) - c) * step_mm
            dv = (float(cx) - c) * step_mm
            shift = du * us[i] + dv * vs[i]
            s_norm = float(np.linalg.norm(shift))
            if s_norm > max_shift_mm:
                shift = shift * (max_shift_mm / s_norm)
            pts[i] = pts[i] + shift
    return pts


def _orient_and_layout(points_phys: np.ndarray) -> tuple[bool, str, str]:
    """Decide the reading direction and image layout from the vessel's dominant axis (LPS grid,
    identity direction - every current Image_A/V is reoriented to LPS by dicom_preprocess):
      cranio-caudal vessel  -> portrait, start = superior (larger z index);
      left-right vessel     -> landscape, start = patient's right (smaller x), i.e. the
                               radiological convention (patient right on the viewer's left);
      antero-posterior      -> landscape, start = anterior (smaller y).
    Returns (reverse, layout, ends) where ends is 'SI' | 'RL' | 'AP' (start -> end labels)."""
    d = points_phys[-1] - points_phys[0]
    ad = np.abs(d)
    axis = int(np.argmax(ad))
    if axis == 0:
        return bool(d[0] > 0), 'portrait', 'SI'
    if axis == 2:
        return bool(d[2] < 0), 'landscape', 'RL'
    return bool(d[1] < 0), 'landscape', 'AP'


def _centerline_disk_path(vessel_mask_path: Path, mtime_ns: int, ds_mm: float, smooth_mm: float) -> Path:
    name = _vessel_name_from_path(vessel_mask_path)
    key = _cache_key('cl', CPR_CACHE_VERSION, mtime_ns, ds_mm, smooth_mm)
    return _cpr_cache_dir(vessel_mask_path) / f'{name}.cl.{key}.npz'


def _centerline_to_disk(path: Path, cl: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        np.savez_compressed(
            tmp,
            points_idx=cl['points_idx'], points_phys=cl['points_phys'], tangents=cl['tangents'],
            u=cl['u'], v=cl['v'], cum_mm=cl['cum_mm'],
            meta=np.array(json.dumps({'layout': cl['layout'], 'ds_mm': cl['ds_mm'], 'ends': cl.get('ends', ''),
                                      'reason': cl['reason'], 'ok': cl['ok']})),
        )
        # np.savez_compressed appends .npz when the name lacks it
        tmp_real = tmp if tmp.suffix == '.npz' else tmp.with_name(tmp.name + '.npz')
        os.replace(tmp_real, path)
    except Exception:
        logger.debug('centerline disk write failed: %s', path, exc_info=True)


def _centerline_from_disk(path: Path) -> dict[str, Any] | None:
    try:
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            return {
                'ok': bool(meta.get('ok', True)),
                'reason': str(meta.get('reason', '')),
                'points_idx': np.asarray(z['points_idx'], dtype=float),
                'points_phys': np.asarray(z['points_phys'], dtype=float),
                'tangents': np.asarray(z['tangents'], dtype=float),
                'u': np.asarray(z['u'], dtype=float),
                'v': np.asarray(z['v'], dtype=float),
                'cum_mm': np.asarray(z['cum_mm'], dtype=float),
                'layout': str(meta.get('layout', 'portrait')), 'ends': str(meta.get('ends', '')),
                'ds_mm': float(meta.get('ds_mm', 0.5)),
            }
    except Exception:
        logger.debug('centerline disk read failed: %s', path, exc_info=True)
        return None


def _compute_vessel_centerline(path_str: str, ds_mm: float, smooth_mm: float) -> dict[str, Any]:
    vol = _load_volume(path_str)
    arr = vol['array']
    spacing_xyz = vol['spacing']
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)

    # Skeletonize/order on just the vessel's own bounding box, not the whole CT-sized grid --
    # BinaryThinning + the Python-side graph/Dijkstra walk over the full volume is extremely slow
    # (minutes) on a 512x512xN array; cropped to the vessel's own extent it's a few seconds.
    bbox = _get_bbox(arr, margin=8)
    if bbox is None:
        return _empty_centerline('empty_mask')
    cropped = np.asarray(arr[bbox])
    path_idx_local, _ = _order_centerline_points(cropped, spacing_xyz)
    if path_idx_local is None or len(path_idx_local) < 5:
        return _empty_centerline('skeleton_too_short')
    mins = np.array([s.start for s in bbox], dtype=float)
    path_idx = path_idx_local + mins[None, :]
    path_phys = path_idx * spacing_zyx[None, :]

    path_phys_smooth = _smooth_phys_points(path_phys, win=5)
    cum = _compute_cumdist(path_phys_smooth)
    total_len = float(cum[-1]) if cum is not None and len(cum) else 0.0
    if total_len < max(ds_mm * 4.0, 2.0):
        return _empty_centerline('centerline_too_short')

    res_phys, _ = _resample_uniform(path_phys_smooth, ds_mm)
    res_phys = _smooth_resampled(res_phys, smooth_mm, ds_mm)

    # Re-centre in the lumen (see _recenter_in_lumen), then smooth + resample once more so the
    # final path is uniform in arc length again.
    try:
        res_phys = _recenter_in_lumen(res_phys, cropped, mins, spacing_zyx)
        res_phys, _ = _resample_uniform(res_phys, ds_mm)
        res_phys = _smooth_resampled(res_phys, smooth_mm, ds_mm)
        res_phys, target_cum = _resample_uniform(res_phys, ds_mm)
    except Exception:
        logger.warning('lumen re-centring failed; using the skeleton path', exc_info=True)
        res_phys, target_cum = _resample_uniform(res_phys, ds_mm)

    reverse, layout, ends = _orient_and_layout(res_phys)
    if reverse:
        res_phys = res_phys[::-1].copy()

    tangents = _tangents_of(res_phys)
    us, vs = _transport_frames(tangents)
    if us is None:
        return _empty_centerline('degenerate_tangent')

    return {
        'ok': True,
        'reason': '',
        'points_idx': res_phys / spacing_zyx[None, :],
        'points_phys': res_phys,
        'tangents': tangents,
        'u': us,
        'v': vs,
        'cum_mm': target_cum,
        'layout': layout, 'ends': ends,
        'ds_mm': float(ds_mm),
    }


@lru_cache(maxsize=64)
def _get_vessel_centerline_cached(path_str: str, mtime_ns: int, ds_mm: float, smooth_mm: float) -> dict[str, Any]:
    path = Path(path_str)
    disk = _centerline_disk_path(path, mtime_ns, ds_mm, smooth_mm)
    cached = _centerline_from_disk(disk)
    if cached is not None:
        return cached
    cl = _compute_vessel_centerline(path_str, ds_mm, smooth_mm)
    if cl['ok']:
        _centerline_to_disk(disk, cl)
    return cl


def get_vessel_centerline(vessel_mask_path: str | Path, ds_mm: float = 0.5, smooth_mm: float = 2.0) -> dict[str, Any]:
    """Ordered, lumen-centred, uniformly-resampled vessel centerline with a parallel-transport
    (u, v) frame at each point, oriented superior/right/anterior-first (see _orient_and_layout).
    Suitable for straightened/stretched CPR resampling. See module docstring."""
    path = Path(vessel_mask_path)
    if not path.exists():
        return _empty_centerline('mask_not_found')
    return _get_vessel_centerline_cached(str(path), path.stat().st_mtime_ns, float(ds_mm), float(smooth_mm))


# ---------------------------------------------------------------------------
# Window / naming helpers
# ---------------------------------------------------------------------------

def _infer_phase_default_window(vessel_name: str) -> tuple[float, float]:
    name = (vessel_name or '').strip()
    upper = name.upper()
    if upper in {v.upper() for v in ARTERY_VESSELS}:
        return ARTERY_DEFAULT_WL, ARTERY_DEFAULT_WW
    if upper in {v.upper() for v in VEIN_VESSELS}:
        return VEIN_DEFAULT_WL, VEIN_DEFAULT_WW
    return float(DEFAULT_WL), float(DEFAULT_WW)


def resolve_window(vessel_name: str, window: str | None, wl: float | None, ww: float | None) -> tuple[float, float]:
    """``window``: 'angio' (per-vessel CTA-style default), 'soft' (abdominal soft tissue) or
    'custom'/'viewer' (use the wl/ww given, e.g. the viewer's current window)."""
    w = (window or 'angio').strip().lower()
    if w in {'custom', 'viewer'} and wl is not None and ww is not None:
        return float(wl), max(float(ww), 1.0)
    if w == 'soft':
        return SOFT_TISSUE_WL, SOFT_TISSUE_WW
    if wl is not None and ww is not None and w not in {'angio', 'soft'}:
        return float(wl), max(float(ww), 1.0)
    return _infer_phase_default_window(vessel_name)


def _vessel_name_from_path(vessel_mask_path: str | Path) -> str:
    p = Path(vessel_mask_path)
    name = p.name
    if name.endswith('.nii.gz'):
        return name[:-7]
    return p.stem


def infer_vessel_phase(vessel_name: str) -> str:
    v = (vessel_name or '').strip()
    if v in VEIN_VESSELS:
        return 'V'
    return 'A'


# ---------------------------------------------------------------------------
# Sampling on a memmapped volume
# ---------------------------------------------------------------------------

class _SubVolume:
    """float32 copy of just the bounding box of a set of sample coordinates. ``arr`` is typically a
    650 MB np.memmap: slicing reads only the needed block from NFS instead of ``arr.astype`` of the
    whole volume (1.3 GB per render, which is what used to stall the single-process server)."""

    def __init__(self, arr: np.ndarray, coord_sets: list[np.ndarray], pad: int = 2):
        shape = np.array(arr.shape, dtype=int)
        lo = np.array([np.inf, np.inf, np.inf])
        hi = np.array([-np.inf, -np.inf, -np.inf])
        for c in coord_sets:
            flat = c.reshape(-1, 3)
            lo = np.minimum(lo, np.nanmin(flat, axis=0))
            hi = np.maximum(hi, np.nanmax(flat, axis=0))
        lo_i = np.clip(np.floor(lo).astype(int) - pad, 0, shape)
        hi_i = np.clip(np.ceil(hi).astype(int) + pad + 1, 0, shape)
        self.lo = lo_i
        if np.any(hi_i <= lo_i):
            self.sub = np.zeros((1, 1, 1), dtype=np.float32)
            self.empty = True
        else:
            self.sub = np.asarray(arr[lo_i[0]:hi_i[0], lo_i[1]:hi_i[1], lo_i[2]:hi_i[2]], dtype=np.float32)
            self.empty = False

    def sample(self, coords: np.ndarray, order: int, cval: float) -> np.ndarray:
        out_shape = coords.shape[:-1]
        if self.empty:
            return np.full(out_shape, cval, dtype=np.float32)
        flat = coords.reshape(-1, 3) - self.lo[None, :]
        out = map_coordinates(self.sub, [flat[:, 0], flat[:, 1], flat[:, 2]], order=order,
                              mode='constant', cval=cval, output=np.float32)
        return out.reshape(out_shape)


def _pca_frame(points_phys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(e1, e2, e3): e1 = main axis (aligned with start->end), e2 = in-plane bend direction,
    e3 = e1 x e2."""
    centered = points_phys - points_phys.mean(axis=0)
    cov = (centered.T @ centered) / max(len(points_phys), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    e1 = eigvecs[:, 0]
    chord = points_phys[-1] - points_phys[0]
    if np.dot(e1, chord) < 0:
        e1 = -e1
    e2 = eigvecs[:, 1]
    e2 = e2 - np.dot(e2, e1) * e1
    n2 = np.linalg.norm(e2)
    if n2 < 1e-6:
        e2, _ = _make_plane_basis_from_tangent(e1)
    else:
        e2 = e2 / n2
    e3 = np.cross(e1, e2)
    e3 = e3 / (np.linalg.norm(e3) + 1e-12)
    return e1, e2, e3


def _surface_straight(cl: dict[str, Any], theta_deg: float, half_width_mm: float, step_mm: float):
    """Straightened CPR surface: (N, M, 3) physical points, (N, 3) surface normals, column mm."""
    points = cl['points_phys']
    th = np.radians(theta_deg)
    d = np.cos(th) * cl['u'] + np.sin(th) * cl['v']
    normal = -np.sin(th) * cl['u'] + np.cos(th) * cl['v']
    cols = np.arange(-half_width_mm, half_width_mm + 1e-6, step_mm)
    surf = points[:, None, :] + cols[None, :, None] * d[:, None, :]
    centre_col = np.full(len(points), (len(cols) - 1) / 2.0)
    return surf, normal, cols, centre_col


def _surface_stretched(cl: dict[str, Any], theta_deg: float, half_width_mm: float, step_mm: float):
    """Stretched CPR surface: generating lines all parallel to v(theta) = cos*e2 + sin*e3 (the
    'vector of interest' rotated about the vessel's main axis), rows uniform in arc length."""
    points = cl['points_phys']
    tangents = cl['tangents']
    e1, e2, e3 = _pca_frame(points)
    th = np.radians(theta_deg)
    v = np.cos(th) * e2 + np.sin(th) * e3
    lateral = (points - points[0]) @ v
    lo = float(lateral.min()) - half_width_mm
    hi = float(lateral.max()) + half_width_mm
    if hi - lo > CPR_MAX_WIDTH_MM:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - CPR_MAX_WIDTH_MM / 2, mid + CPR_MAX_WIDTH_MM / 2
    cols = np.arange(lo, hi + 1e-6, step_mm)
    surf = points[:, None, :] + (cols[None, :] - lateral[:, None])[..., None] * v[None, None, :]
    normal = np.cross(tangents, v[None, :])
    norms = np.linalg.norm(normal, axis=1)
    fallback = np.cross(e1, v)
    fallback = fallback / (np.linalg.norm(fallback) + 1e-12)
    bad = norms < 1e-6
    normal[bad] = fallback
    normal[~bad] = normal[~bad] / norms[~bad, None]
    centre_col = (lateral - cols[0]) / step_mm
    return surf, normal, cols, centre_col


def _sample_surface(arr: np.ndarray, surf: np.ndarray, normal: np.ndarray, spacing_zyx: np.ndarray,
                    slab_mm: float, step_mm: float) -> tuple[np.ndarray, _SubVolume]:
    """Thin-slab MIP of the CT across the CPR surface (slab_mm == 0 -> the surface itself)."""
    k = int(round(max(0.0, slab_mm) / 2.0 / step_mm)) if slab_mm > step_mm / 2 else 0
    offsets = np.arange(-k, k + 1) * step_mm
    coord_sets = [(surf + o * normal[:, None, :]) / spacing_zyx for o in offsets]
    sub = _SubVolume(arr, coord_sets)
    out = None
    for coords in coord_sets:
        samp = sub.sample(coords, order=1, cval=CPR_BACKGROUND_HU)
        out = samp if out is None else np.maximum(out, samp)
    return out, sub


def _mask_on_surface(mask_arr: np.ndarray | None, surf_idx: np.ndarray) -> np.ndarray | None:
    """Binary mask sampled on a surface. Linear interpolation of the 0/1 mask thresholded at 0.5
    gives a smooth contour instead of the nearest-neighbour staircase."""
    if mask_arr is None:
        return None
    sub = _SubVolume(mask_arr, [surf_idx])
    if not sub.empty:
        sub.sub = (sub.sub > 0).astype(np.float32)
    return sub.sample(surf_idx, order=1, cval=0.0) > 0.5


def _mask_on_slab(mask_arr: np.ndarray | None, surf: np.ndarray, normal: np.ndarray,
                  spacing_zyx: np.ndarray, slab_mm: float, step_mm: float) -> np.ndarray | None:
    """Mask projected through the same thin slab as the CT MIP, so tumour that brightens the slab is
    also coloured."""
    if mask_arr is None:
        return None
    k = int(round(max(0.0, slab_mm) / 2.0 / step_mm)) if slab_mm > step_mm / 2 else 0
    offsets = np.arange(-k, k + 1) * step_mm
    coord_sets = [(surf + o * normal[:, None, :]) / spacing_zyx for o in offsets]
    sub = _SubVolume(mask_arr, coord_sets)
    if sub.empty:
        return np.zeros(surf.shape[:2], dtype=bool)
    sub.sub = (sub.sub > 0).astype(np.float32)
    out = None
    for coords in coord_sets:
        m = sub.sample(coords, order=1, cval=0.0) > 0.5
        out = m if out is None else (out | m)
    return out


# ---------------------------------------------------------------------------
# Tumour focus: where (and in which direction) the tumour is closest to the vessel
# ---------------------------------------------------------------------------

def _extend_centerline(cl: dict[str, Any], ext_mm: float = CPR_EXTEND_MM) -> tuple[dict[str, Any], int]:
    """Copy of ``cl`` extended straight past both ends along the end tangents (frames held
    constant). Returns (extended, n_front); vessel index i == extended index i + n_front."""
    ds = float(cl.get('ds_mm') or 0.5)
    k = max(0, int(round(ext_mm / ds)))
    if k == 0:
        return cl, 0
    p = cl['points_phys']
    t0 = p[1] - p[0]
    t0 = t0 / (np.linalg.norm(t0) + 1e-12)
    t1 = p[-1] - p[-2]
    t1 = t1 / (np.linalg.norm(t1) + 1e-12)
    steps = np.arange(1, k + 1, dtype=float) * ds
    front = p[0][None, :] - steps[::-1, None] * t0[None, :]
    back = p[-1][None, :] + steps[:, None] * t1[None, :]
    pts = np.concatenate([front, p, back], axis=0)

    def pad(a):
        return np.concatenate([np.repeat(a[:1], k, axis=0), a, np.repeat(a[-1:], k, axis=0)], axis=0)

    ext = dict(cl)
    ext['points_phys'] = pts
    ext['tangents'] = pad(cl['tangents'])
    ext['u'] = pad(cl['u'])
    ext['v'] = pad(cl['v'])
    ext['cum_mm'] = np.arange(len(pts), dtype=float) * ds
    return ext, k


@lru_cache(maxsize=64)
def _tumor_points_cached(tumor_path_str: str, mtime_ns: int, max_points: int = 40000) -> np.ndarray | None:
    """Physical (zyx mm) coordinates of the tumour voxels (surface-biased subsample)."""
    del mtime_ns
    vol = _load_volume(tumor_path_str)
    arr = vol['array']
    sp = vol['spacing']
    spacing_zyx = np.array([sp[2], sp[1], sp[0]], dtype=float)
    bbox = _get_bbox(arr, margin=1)
    if bbox is None:
        return None
    crop = np.asarray(arr[bbox]) > 0
    edge = np.logical_xor(crop, ndimage.binary_erosion(crop, iterations=1, border_value=0))
    pts = np.argwhere(edge if edge.any() else crop).astype(float)
    if len(pts) > max_points:
        sel = np.random.default_rng(0).choice(len(pts), size=max_points, replace=False)
        pts = pts[sel]
    mins = np.array([s.start for s in bbox], dtype=float)
    return (pts + mins) * spacing_zyx


def _tumor_focus(cl_ext: dict[str, Any], n_front: int, tumor_path: str) -> dict[str, Any] | None:
    """Point of closest tumour approach along the (extended) centerline and the local tumour
    direction there. Indices are in VESSEL index space (may be negative / past the end when the
    tumour sits beyond a vessel end)."""
    if not tumor_path:
        return None
    try:
        tp = Path(tumor_path)
        tpts = _tumor_points_cached(str(tp), tp.stat().st_mtime_ns)
    except Exception:
        logger.debug('tumor focus: load failed', exc_info=True)
        return None
    if tpts is None or len(tpts) == 0:
        return None
    from scipy.spatial import cKDTree
    pts = cl_ext['points_phys']
    dist, nn = cKDTree(tpts).query(pts, k=1)
    j = int(np.argmin(dist))
    p = pts[j]
    local = tpts[np.linalg.norm(tpts - p[None, :], axis=1) <= CPR_FOCUS_LOCAL_MM]
    if len(local) == 0:
        local = tpts[nn[j]][None, :]
    target = local.mean(axis=0)
    d = target - p
    if np.linalg.norm(d) < 1e-6:
        d = tpts[nn[j]] - p
    return {
        'ext_idx': j,
        'idx': j - n_front,
        'dist_mm': float(dist[j]),
        'dir': d,
        'local': local,
    }


def _auto_theta(cl_ext: dict[str, Any], focus: dict[str, Any], mode: str) -> float:
    """Theta (deg, 0..180) whose cutting plane passes through the tumour at the focus point."""
    d = focus['dir']
    if mode == 'stretched':
        _e1, e2, e3 = _pca_frame(cl_ext['points_phys'])
        a, b = float(np.dot(d, e2)), float(np.dot(d, e3))
    else:
        j = focus['ext_idx']
        a, b = float(np.dot(d, cl_ext['u'][j])), float(np.dot(d, cl_ext['v'][j]))
    if abs(a) < 1e-9 and abs(b) < 1e-9:
        return 0.0
    return float(np.degrees(np.arctan2(b, a)) % 180.0)


def _auto_half_width(cl_ext: dict[str, Any], focus: dict[str, Any], theta_deg: float, mode: str) -> float:
    """Half width that keeps the local tumour inside the image (+8 mm margin)."""
    j = focus['ext_idx']
    th = np.radians(theta_deg)
    if mode == 'stretched':
        _e1, e2, e3 = _pca_frame(cl_ext['points_phys'])
        dirv = np.cos(th) * e2 + np.sin(th) * e3
    else:
        dirv = np.cos(th) * cl_ext['u'][j] + np.sin(th) * cl_ext['v'][j]
    proj = np.abs((focus['local'] - cl_ext['points_phys'][j][None, :]) @ dirv)
    need = float(np.percentile(proj, 95)) + 8.0 if len(proj) else CPR_DEFAULT_HALF_WIDTH_MM
    return float(np.clip(need, CPR_DEFAULT_HALF_WIDTH_MM, CPR_AUTO_MAX_HALF_WIDTH_MM))


def _contour(mask2d: np.ndarray) -> np.ndarray:
    m = mask2d.astype(bool)
    if not m.any():
        return m
    return np.logical_xor(m, ndimage.binary_erosion(m, iterations=1, border_value=0))


def _compose_rgba(gray: np.ndarray, tumor2d: np.ndarray | None, vessel2d: np.ndarray | None,
                  tumor_alpha: float = 0.22) -> np.ndarray:
    h, w = gray.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = gray
    rgba[..., 1] = gray
    rgba[..., 2] = gray
    rgba[..., 3] = 255
    if tumor2d is not None and tumor2d.any():
        a = float(np.clip(tumor_alpha, 0.0, 1.0))
        base = rgba[..., :3].astype(np.float32)
        red = np.array(TUMOR_RGB, dtype=np.float32)
        blended = base * (1.0 - a) + red[None, None, :] * a
        rgba[tumor2d, :3] = blended[tumor2d].astype(np.uint8)
        edge = _contour(tumor2d)
        rgba[edge, 0], rgba[edge, 1], rgba[edge, 2] = TUMOR_RGB
    if vessel2d is not None and vessel2d.any():
        edge = _contour(vessel2d)
        rgba[edge, 0], rgba[edge, 1], rgba[edge, 2] = VESSEL_RGB
    return rgba


def _normalize_mode(mode: str | None) -> str:
    m = (mode or 'straight').strip().lower()
    if m in {'curved', 'stretched', 'stretch'}:
        return 'stretched'
    return 'straight'


def _normalize_layout(layout: str | None, auto_layout: str) -> str:
    lay = (layout or 'auto').strip().lower()
    if lay in {'portrait', 'landscape'}:
        return lay
    return auto_layout if auto_layout in {'portrait', 'landscape'} else 'portrait'


def _render_cpr_image(arr, spacing_zyx, cl, mode, theta_req, hw_req, wl, ww,
                      tumor_arr, vessel_arr, slab_mm, layout, tumor_path_str='') -> tuple[bytes, dict[str, Any]]:
    """Render one CPR. ``theta_req`` / ``hw_req`` may be None = automatic: the cutting plane is
    turned through the tumour at its point of closest approach to the vessel and the width is
    grown to keep that tumour in frame. The centerline is extended CPR_EXTEND_MM past both ends."""
    step = CPR_STEP_MM
    cl_ext, n_front = _extend_centerline(cl)
    focus = _tumor_focus(cl_ext, n_front, tumor_path_str) if tumor_path_str else None
    theta_auto = theta_req is None
    if theta_auto:
        theta_deg = _auto_theta(cl_ext, focus, mode) if focus is not None else 0.0
    else:
        theta_deg = float(theta_req)
    if hw_req is None:
        half_width_mm = _auto_half_width(cl_ext, focus, theta_deg, mode) if focus is not None else CPR_DEFAULT_HALF_WIDTH_MM
    else:
        half_width_mm = float(hw_req)
    if mode == 'stretched':
        surf, normal, cols, centre_col = _surface_stretched(cl_ext, theta_deg, half_width_mm, step)
    else:
        surf, normal, cols, centre_col = _surface_straight(cl_ext, theta_deg, half_width_mm, step)
    sampled, _ = _sample_surface(arr, surf, normal, spacing_zyx, slab_mm, step)
    gray = _normalize_slice(sampled, wl, ww)
    tumor2d = _mask_on_slab(tumor_arr, surf, normal, spacing_zyx, slab_mm, step)
    vessel2d = _mask_on_surface(vessel_arr, surf / spacing_zyx)
    rgba = _compose_rgba(gray, tumor2d, vessel2d)
    lay = _normalize_layout(layout, cl.get('layout', 'portrait'))
    if lay == 'landscape':
        rgba = np.ascontiguousarray(rgba.transpose(1, 0, 2))
    ds = float(cl.get('ds_mm') or 0.5)
    info = {
        'mode': mode,
        'layout': lay,
        'step_mm': step,
        'n_arc': int(surf.shape[0]),
        'n_lat': int(surf.shape[1]),
        'arc_offset': int(n_front),          # image row of vessel index 0
        'n_vessel': int(len(cl['points_phys'])),
        'length_mm': float(cl['cum_mm'][-1]),
        'width_mm': float(cols[-1] - cols[0]),
        'half_width_mm': round(float(half_width_mm), 1),
        'ds_mm': ds,
        'theta_deg': round(float(theta_deg), 1),
        'theta_auto': bool(theta_auto),
        'slab_mm': float(slab_mm),
        'wl': float(wl),
        'ww': float(ww),
        'centre_col_mean': float(np.mean(centre_col)),
        'has_tumor': bool(tumor2d is not None and tumor2d.any()),
        'tumor_px': int(tumor2d.sum()) if tumor2d is not None else 0,
        'ends': str(cl.get('ends') or ''),
    }
    if focus is not None:
        info['focus_idx'] = int(focus['idx'])
        info['focus_dist_mm'] = round(float(focus['dist_mm']), 1)
        info['focus_col'] = round(float(centre_col[focus['ext_idx']]), 1)
    return _png_bytes_from_rgba(rgba), info


def _render_disk_paths(vessel_mask_path: Path, key: str) -> tuple[Path, Path]:
    name = _vessel_name_from_path(vessel_mask_path)
    d = _cpr_cache_dir(vessel_mask_path)
    return d / f'{name}.cpr.{key}.png', d / f'{name}.cpr.{key}.json'


@lru_cache(maxsize=192)
def _render_vessel_cpr_cached(
    image_path_str: str, img_mtime_ns: int,
    vessel_path_str: str, vessel_mtime_ns: int,
    tumor_path_str: str, tumor_mtime_ns: int,
    mode: str, theta_key: str, hw_key: str,
    wl: float, ww: float,
    tumor_overlay: bool, vessel_outline: bool, slab_mm: float, layout: str,
) -> tuple[bytes, dict[str, Any]]:
    vessel_path = Path(vessel_path_str)
    key = _cache_key('cpr', CPR_CACHE_VERSION, img_mtime_ns, vessel_mtime_ns, tumor_mtime_ns,
                     mode, theta_key, hw_key, wl, ww, int(tumor_overlay), int(vessel_outline), slab_mm, layout)
    png_path, json_path = _render_disk_paths(vessel_path, key)
    png = _disk_read_bytes(png_path)
    if png is not None:
        try:
            info = json.loads(json_path.read_text(encoding='utf-8'))
            return png, info
        except Exception:
            pass

    cl = get_vessel_centerline(vessel_path_str)
    if not cl['ok']:
        raise RuntimeError(cl.get('reason') or 'centerline_failed')

    vol = _load_volume(image_path_str)
    arr = vol['array']
    spacing_xyz = vol['spacing']
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)

    tumor_arr = None
    if tumor_path_str:
        try:
            tvol = _load_volume(tumor_path_str)
            if tvol['array'].shape == arr.shape:
                tumor_arr = tvol['array']
            else:
                tumor_path_str = ''
        except Exception:
            logger.warning('CPR: failed to load tumor mask %s', tumor_path_str, exc_info=True)
            tumor_path_str = ''
    vessel_arr = None
    if vessel_outline:
        try:
            vvol = _load_volume(vessel_path_str)
            if vvol['array'].shape == arr.shape:
                vessel_arr = vvol['array']
        except Exception:
            logger.warning('CPR: failed to load vessel mask %s', vessel_path_str, exc_info=True)

    theta_req = None if theta_key == 'auto' else float(theta_key)
    hw_req = None if hw_key == 'auto' else float(hw_key)
    png, info = _render_cpr_image(arr, spacing_zyx, cl, mode, theta_req, hw_req, wl, ww,
                                  tumor_arr if tumor_overlay else None, vessel_arr, slab_mm, layout,
                                  tumor_path_str=tumor_path_str)
    _disk_write_bytes(png_path, png)
    _disk_write_bytes(json_path, json.dumps(info).encode('utf-8'))
    return png, info


def _parse_auto(value, ndigits: int) -> str:
    if value is None:
        return 'auto'
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {'', 'auto', 'none'}:
            return 'auto'
        value = float(s)
    return str(round(float(value), ndigits))


def render_vessel_cpr(
    image_path: str | Path,
    vessel_mask_path: str | Path,
    tumor_mask_path: str | Path | None,
    mode: str = 'straight',
    theta_deg: float | str | None = 'auto',
    half_width_mm: float | str | None = 'auto',
    wl: float | None = None,
    ww: float | None = None,
    tumor_overlay: bool = False,
    tumor_alpha: float = 0.22,
    vessel_outline: bool = False,
    slab_mm: float = CPR_DEFAULT_SLAB_MM,
    layout: str = 'auto',
    window: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Render a straightened or stretched CPR PNG for one vessel. ``theta_deg`` / ``half_width_mm``
    'auto' (default) aim the cut through the tumour and keep it in frame. Returns (png_bytes, info)
    where info carries layout / sampling / focus metadata for the viewer overlays. Raises
    RuntimeError (short machine-readable reason) if the centerline cannot be built."""
    del tumor_alpha  # fixed in _compose_rgba; kept for signature compatibility
    image_path = Path(image_path)
    vessel_mask_path = Path(vessel_mask_path)
    tumor_path = Path(tumor_mask_path) if tumor_mask_path else None

    if not image_path.exists():
        raise RuntimeError('image_not_found')
    if not vessel_mask_path.exists():
        raise RuntimeError('vessel_mask_not_found')

    vessel_name = _vessel_name_from_path(vessel_mask_path)
    wl_eff, ww_eff = resolve_window(vessel_name, window, wl, ww)

    # The tumour steers the auto cut even when its colour overlay is switched off.
    tumor_path_str = str(tumor_path) if (tumor_path is not None and tumor_path.exists()) else ''
    tumor_mtime = tumor_path.stat().st_mtime_ns if tumor_path_str else -1
    slab = float(np.clip(float(slab_mm or 0.0), 0.0, CPR_MAX_SLAB_MM))
    lay = (layout or 'auto').strip().lower()
    if lay not in {'auto', 'portrait', 'landscape'}:
        lay = 'auto'

    return _render_vessel_cpr_cached(
        str(image_path), image_path.stat().st_mtime_ns,
        str(vessel_mask_path), vessel_mask_path.stat().st_mtime_ns,
        tumor_path_str, tumor_mtime,
        _normalize_mode(mode),
        _parse_auto(theta_deg, 1),
        _parse_auto(half_width_mm, 2),
        round(wl_eff, 3), round(ww_eff, 3),
        bool(tumor_overlay), bool(vessel_outline), round(slab, 2), lay,
    )


# ---------------------------------------------------------------------------
# Cross-section at one centerline point (viewer inset)
# ---------------------------------------------------------------------------

def _draw_cut_line(rgba: np.ndarray, theta_deg: float, every: int = 6, on: int = 3) -> None:
    """Dashed line through the centre along the straight-CPR cutting direction (angle theta in the
    (u, v) plane; image rows = u, columns = v)."""
    h, w = rgba.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    th = np.radians(theta_deg)
    du, dv = np.cos(th), np.sin(th)
    r = int(np.hypot(h, w))
    for s in range(-r, r + 1):
        if (abs(s) % every) >= on:
            continue
        y = int(round(cy + s * du))
        x = int(round(cx + s * dv))
        if 0 <= y < h and 0 <= x < w:
            rgba[y, x, 0], rgba[y, x, 1], rgba[y, x, 2] = CUT_LINE_RGB


@lru_cache(maxsize=256)
def _render_cross_section_cached(
    image_path_str: str, img_mtime_ns: int,
    vessel_path_str: str, vessel_mtime_ns: int,
    tumor_path_str: str, tumor_mtime_ns: int,
    idx: int, size_mm: float, theta_deg: float, wl: float, ww: float, vessel_outline: bool,
) -> tuple[bytes, dict[str, Any]]:
    del img_mtime_ns, vessel_mtime_ns, tumor_mtime_ns
    cl0 = get_vessel_centerline(vessel_path_str)
    if not cl0['ok']:
        raise RuntimeError(cl0.get('reason') or 'centerline_failed')
    # Same extended centerline as the CPR image, so a click past a vessel end still has a plane.
    cl, n_front = _extend_centerline(cl0)
    n = len(cl['points_phys'])
    i = int(np.clip(int(idx) + n_front, 0, n - 1))
    ds = float(cl0.get('ds_mm') or 0.5)

    vol = _load_volume(image_path_str)
    arr = vol['array']
    spacing_xyz = vol['spacing']
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)

    centre = cl['points_phys'][i]
    u = cl['u'][i]
    v = cl['v'][i]
    half = size_mm / 2.0
    coords = np.arange(-half, half + 1e-6, SECTION_STEP_MM)
    uu, vv = np.meshgrid(coords, coords, indexing='ij')
    plane = centre[None, None, :] + uu[..., None] * u[None, None, :] + vv[..., None] * v[None, None, :]
    plane_idx = plane / spacing_zyx
    sub = _SubVolume(arr, [plane_idx])
    gray = _normalize_slice(sub.sample(plane_idx, order=1, cval=CPR_BACKGROUND_HU), wl, ww)

    tumor_arr = None
    vessel_arr = None
    if tumor_path_str:
        try:
            tvol = _load_volume(tumor_path_str)
            if tvol['array'].shape == arr.shape:
                tumor_arr = tvol['array']
        except Exception:
            logger.debug('section: tumor load failed', exc_info=True)
    try:
        vvol = _load_volume(vessel_path_str)
        if vvol['array'].shape == arr.shape:
            vessel_arr = vvol['array']
    except Exception:
        logger.debug('section: vessel load failed', exc_info=True)

    tumor2d = _mask_on_surface(tumor_arr, plane_idx)
    vessel2d_fine = _mask_on_surface(vessel_arr, plane_idx)
    rgba = _compose_rgba(gray, tumor2d, vessel2d_fine if vessel_outline else None)
    _draw_cut_line(rgba, theta_deg)

    info: dict[str, Any] = {
        'idx': i - n_front, 'arclen_mm': round((i - n_front) * ds, 1), 'size_mm': float(size_mm),
        'step_mm': SECTION_STEP_MM, 'angle_deg': None, 'relation': '',
    }
    # Contact angle on this exact plane, with the same 0.5 mm / 2 mm rules as the report geometry.
    if tumor_arr is not None and vessel_arr is not None:
        try:
            c05 = np.arange(-10.0, 10.0 + 1e-6, 0.5)
            u05, v05 = np.meshgrid(c05, c05, indexing='ij')
            p05 = centre[None, None, :] + u05[..., None] * u[None, None, :] + v05[..., None] * v[None, None, :]
            p05_idx = p05 / spacing_zyx
            vessel05 = _mask_on_surface(vessel_arr, p05_idx)
            tumor05 = _mask_on_surface(tumor_arr, p05_idx)
            angle, relation, _cov = _compute_angle_on_plane(
                vessel05.astype(np.uint8), tumor05.astype(np.uint8), plane_step_mm=0.5, contact_mm=CONTACT_DIST_MM)
            info['angle_deg'] = float(angle)
            info['relation'] = str(relation)
        except Exception:
            logger.debug('section: angle computation failed', exc_info=True)
    return _png_bytes_from_rgba(rgba), info


def render_vessel_cross_section(
    image_path: str | Path,
    vessel_mask_path: str | Path,
    tumor_mask_path: str | Path | None,
    idx: int,
    size_mm: float = SECTION_DEFAULT_SIZE_MM,
    theta_deg: float = 0.0,
    wl: float | None = None,
    ww: float | None = None,
    window: str | None = None,
    vessel_outline: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Perpendicular cross-section of the CT at centerline point ``idx`` (same index space as the
    CPR rows / ``get_vessel_cpr_meta``), with tumor fill+contour, optional vessel contour and the
    straight-CPR cut line. Returns (png, info) with the contact angle measured on that plane."""
    image_path = Path(image_path)
    vessel_mask_path = Path(vessel_mask_path)
    tumor_path = Path(tumor_mask_path) if tumor_mask_path else None
    if not image_path.exists():
        raise RuntimeError('image_not_found')
    if not vessel_mask_path.exists():
        raise RuntimeError('vessel_mask_not_found')
    vessel_name = _vessel_name_from_path(vessel_mask_path)
    wl_eff, ww_eff = resolve_window(vessel_name, window, wl, ww)
    tumor_path_str = str(tumor_path) if (tumor_path is not None and tumor_path.exists()) else ''
    tumor_mtime = tumor_path.stat().st_mtime_ns if tumor_path_str else -1
    size = float(np.clip(float(size_mm or SECTION_DEFAULT_SIZE_MM), 10.0, 100.0))
    return _render_cross_section_cached(
        str(image_path), image_path.stat().st_mtime_ns,
        str(vessel_mask_path), vessel_mask_path.stat().st_mtime_ns,
        tumor_path_str, tumor_mtime,
        int(idx), round(size, 1), round(float(theta_deg), 1), round(wl_eff, 3), round(ww_eff, 3),
        bool(vessel_outline),
    )


# ---------------------------------------------------------------------------
# Contact meta (auto-navigation)
# ---------------------------------------------------------------------------

def _meta_disk_path(vessel_mask_path: Path, vessel_mtime_ns: int, tumor_mtime_ns: int) -> Path:
    name = _vessel_name_from_path(vessel_mask_path)
    key = _cache_key('meta', CPR_CACHE_VERSION, vessel_mtime_ns, tumor_mtime_ns, int(CPR_RADIUS_AWARE_CONTACT))
    return _cpr_cache_dir(vessel_mask_path) / f'{name}.meta.{key}.json'


def _nearest_centerline_idx(cl: dict[str, Any], point_idx_full, spacing_zyx: np.ndarray) -> int:
    p_phys = np.asarray(point_idx_full, dtype=float) * spacing_zyx
    dists = np.linalg.norm(cl['points_phys'] - p_phys[None, :], axis=1)
    return int(np.argmin(dists))


def get_vessel_cpr_meta(
    image_path: str | Path,
    vessel_mask_path: str | Path,
    tumor_mask_path: str | Path | None,
) -> dict[str, Any]:
    """Centerline length + tumor-contact locator for auto-navigating the CPR to the point of
    maximum tumor-vessel contact. `contact_idx` indexes into the SAME resampled centerline
    returned by `get_vessel_centerline` (i.e. directly usable as a row index into the straightened
    CPR image / as ``idx`` for ``render_vessel_cross_section``)."""
    del image_path  # not needed for meta; kept for a symmetric/future-proof signature
    vessel_mask_path = Path(vessel_mask_path)
    tumor_mask_path = Path(tumor_mask_path) if tumor_mask_path else None
    vessel_name = _vessel_name_from_path(vessel_mask_path)
    def_wl, def_ww = _infer_phase_default_window(vessel_name)

    base: dict[str, Any] = {
        'ok': False, 'reason': '', 'length_mm': 0.0, 'n_points': 0, 'ds_mm': 0.5, 'layout': 'portrait',
        'contact_idx': None, 'contact_arclen_mm': None, 'contact_angle_deg': None,
        'contact_range_mm': None, 'contact_profile': [],
        'default_wl': def_wl, 'default_ww': def_ww, 'vessel': vessel_name,
    }

    cl = get_vessel_centerline(vessel_mask_path)
    if not cl['ok']:
        base['reason'] = cl.get('reason', 'centerline_failed')
        return base

    base['ok'] = True
    base['length_mm'] = float(cl['cum_mm'][-1])
    base['n_points'] = int(len(cl['points_idx']))
    base['ds_mm'] = float(cl.get('ds_mm') or 0.5)
    base['layout'] = str(cl.get('layout') or 'portrait')

    if tumor_mask_path is None or not tumor_mask_path.exists() or not vessel_mask_path.exists():
        base['reason'] = 'no_tumor_mask'
        return base

    v_mtime = vessel_mask_path.stat().st_mtime_ns
    t_mtime = tumor_mask_path.stat().st_mtime_ns
    disk = _meta_disk_path(vessel_mask_path, v_mtime, t_mtime)
    raw = _disk_read_bytes(disk)
    if raw is not None:
        try:
            cached = json.loads(raw.decode('utf-8'))
            if cached.get('ok') is not None:
                return cached
        except Exception:
            pass

    try:
        vessel_vol = _load_volume(str(vessel_mask_path))
        vessel_arr = vessel_vol['array']
        spacing_xyz = vessel_vol['spacing']
        tumor_arr = _load_volume(str(tumor_mask_path))['array']
        if tumor_arr.shape != vessel_arr.shape:
            base['reason'] = 'grid_mismatch'
            return base
        spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)

        # Map everything onto the EXTENDED centerline (same rows as the CPR image) and report
        # indices in vessel space: negative / >= n_points means "past that vessel end".
        cl_ext, n_front = _extend_centerline(cl)
        ds = base['ds_mm']

        def to_vessel(pt):
            j = _nearest_centerline_idx(cl_ext, pt, spacing_zyx) - n_front
            return j, round(j * ds, 1)

        focus = _tumor_focus(cl_ext, n_front, str(tumor_mask_path))
        if focus is not None:
            base['focus_idx'] = int(focus['idx'])
            base['focus_arclen_mm'] = round(focus['idx'] * ds, 1)
            base['focus_dist_mm'] = round(float(focus['dist_mm']), 1)

        angle_info = _extract_one_vessel_angle_centerline(tumor_arr, vessel_arr, spacing_xyz,
                                                          radius_aware=CPR_RADIUS_AWARE_CONTACT)
        base['radius_aware'] = bool(CPR_RADIUS_AWARE_CONTACT)
        best_point = angle_info.get('best_point_idx_full')
        best_angle = angle_info.get('max_contact_angle_deg')
        records = angle_info.get('all_contact_angles') or []
        points = angle_info.get('records_points_idx_full') or []
        profile = []
        for rec, pt in zip(records, points):
            j, arc = to_vessel(pt)
            profile.append({'idx': j, 'arclen_mm': arc, 'angle_deg': float(rec.get('angle_deg') or 0.0)})
        profile.sort(key=lambda r: r['idx'])
        base['contact_profile'] = profile
        touching = [r for r in profile if r['angle_deg'] > 0]
        if touching:
            base['contact_range_mm'] = [touching[0]['arclen_mm'], touching[-1]['arclen_mm']]

        if best_point is None or not best_angle:
            base['reason'] = 'no_contact'
        else:
            j, arc = to_vessel(best_point)
            base['contact_idx'] = j
            base['contact_arclen_mm'] = arc
            base['contact_angle_deg'] = float(best_angle)
        _disk_write_bytes(disk, json.dumps(base).encode('utf-8'))
    except Exception:
        logger.exception('get_vessel_cpr_meta: contact computation failed for %s', vessel_mask_path)
        base['reason'] = 'contact_computation_failed'

    return base


# ---------------------------------------------------------------------------
# Prewarm (optional batch pre-rendering of default CPR views)
# ---------------------------------------------------------------------------

def prewarm_vessel_cpr(image_path: str | Path, vessel_mask_path: str | Path, tumor_mask_path: str | Path | None,
                       modes: tuple[str, ...] = ('straight', 'stretched')) -> dict[str, Any]:
    """Build the centerline, contact meta, the default renders and the contact cross-section for
    one vessel so the first click in the viewer is a disk read. Returns a small summary."""
    import time as _time
    t0 = _time.perf_counter()
    out: dict[str, Any] = {'vessel': _vessel_name_from_path(vessel_mask_path), 'ok': False, 'renders': 0}
    try:
        cl = get_vessel_centerline(vessel_mask_path)
        if not cl['ok']:
            out['reason'] = cl.get('reason', 'centerline_failed')
            out['seconds'] = round(_time.perf_counter() - t0, 3)
            return out
        meta = get_vessel_cpr_meta(image_path, vessel_mask_path, tumor_mask_path)
        out['contact_angle_deg'] = meta.get('contact_angle_deg')
        for mode in modes:
            render_vessel_cpr(image_path, vessel_mask_path, tumor_mask_path, mode=mode, theta_deg='auto',
                              tumor_overlay=True, slab_mm=CPR_DEFAULT_SLAB_MM, layout='auto')
            out['renders'] += 1
        idx = meta.get('contact_idx')
        if idx is None:
            idx = meta.get('focus_idx')
        if idx is None:
            idx = int(meta.get('n_points') or 1) // 2
        render_vessel_cross_section(image_path, vessel_mask_path, tumor_mask_path, int(idx))
        out['ok'] = True
    except Exception as exc:
        out['reason'] = str(exc)
    out['seconds'] = round(_time.perf_counter() - t0, 3)
    return out


def clear_cache() -> None:
    with _CACHE_LOCK:
        _get_vessel_centerline_cached.cache_clear()
        _render_vessel_cpr_cached.cache_clear()
        _render_cross_section_cached.cache_clear()
        _tumor_points_cached.cache_clear()
