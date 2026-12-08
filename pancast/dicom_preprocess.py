import os
import json
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pydicom
import SimpleITK as sitk


A_SERIES_NUMBERS = {302, 303}
V_SERIES_NUMBERS = {402, 403}
THIN_SLICE_MAX_MM = 5.0

EXCLUDE_KEYWORDS = [
    "MIP", "MINIP", "VR", "VRT", "3D",
    "SCOUT", "TOPO", "LOCALIZER", "LOC",
    "COR", "CORONAL", "SAG", "SAGITTAL",
    "冠状", "矢状", "重建", "RECON", "CURVED", "CPR"
]

# Force every converted volume to a single canonical orientation so the web viewer's plane
# extraction (which slices the raw Z,Y,X array as axial/coronal/sagittal and ignores direction
# cosines) is always correct. LPS = SimpleITK's identity/default, which the already-canonical
# cases use, so axis0=axial(S-I), axis1=coronal(A-P), axis2=sagittal(L-R). Previously disabled,
# which let axis-permuted series (perm=[0,2,1]) reach the viewer and render mislabeled/blank planes.
FORCE_TARGET_ORIENTATION = True
TARGET_ORIENTATION = "LPS"


def safe_get(ds, key, default=None):
    return getattr(ds, key, default)


def normalize_str(x) -> str:
    if x is None:
        return ""
    return str(x).strip()


PLACEHOLDER_META_TEXTS = {
    "REQ PROC DESC",
    "REQ PROCEDURE DESC",
    "REQ PROCEDURE DESCRIPTION",
    "SCHED PROC DESC",
    "REQUESTED PROCEDURE DESCRIPTION",
    "REQUESTED PROCEDURE DESC",
    "STUDY DESCRIPTION",
    "UNKNOWN",
    "NONE",
    "NULL",
    "/",
}


def is_meaningful_meta_text(x) -> bool:
    s = normalize_str(x)
    if not s:
        return False
    norm = s.replace("_", " ").replace("-", " ").upper()
    if norm in PLACEHOLDER_META_TEXTS:
        return False
    if norm.startswith("SCHED PROC"):
        return False
    if norm.startswith("REQ PROC"):
        return False
    if norm.startswith("REQ PROCEDURE") and len(norm.split()) <= 4:
        return False
    if norm.startswith("REQUESTED PROCEDURE") and len(norm.split()) <= 4:
        return False
    return True


def pick_first_meaningful_meta(*values) -> str:
    for value in values:
        if is_meaningful_meta_text(value):
            return normalize_str(value)
    return ""


def to_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default


def to_int(x, default=None):
    try:
        return int(x)
    except Exception:
        return default


def contains_exclude_keyword(text: str) -> bool:
    t = normalize_str(text).upper()
    return any(k.upper() in t for k in EXCLUDE_KEYWORDS)


def is_dicom_file(path: str) -> bool:
    try:
        pydicom.dcmread(path, stop_before_pixels=True, force=True)
        return True
    except Exception:
        return False


def collect_all_dicom_files(case_root_dir: str) -> List[str]:
    dicom_files = []
    for root, _, files in os.walk(case_root_dir):
        for f in files:
            fp = os.path.join(root, f)
            if is_dicom_file(fp):
                dicom_files.append(fp)
    return dicom_files


def is_thin_slice(meta: Dict) -> bool:
    thickness = to_float(meta.get("slice_thickness", None), None)
    if thickness is None:
        return False
    return thickness < THIN_SLICE_MAX_MM


def get_orientation_tag(meta: Dict) -> str:
    desc = normalize_str(meta.get("series_description", ""))
    protocol = normalize_str(meta.get("protocol_name", ""))
    text = f"{desc} {protocol}".upper()

    if "COR" in text or "CORONAL" in text or "冠状" in text:
        return "COR"
    if "SAG" in text or "SAGITTAL" in text or "矢状" in text:
        return "SAG"
    return "AXIAL_OR_UNKNOWN"


def get_curr_orient(image: sitk.Image) -> str:
    return sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(image.GetDirection())


def maybe_correct_orientation(
    image: sitk.Image,
    force_target_orientation: bool = FORCE_TARGET_ORIENTATION,
    target_orientation: str = TARGET_ORIENTATION,
) -> sitk.Image:
    curr_orient = get_curr_orient(image)
    print(f"读取后方向: {curr_orient}")

    if force_target_orientation and curr_orient != target_orientation:
        image = sitk.DICOMOrient(image, target_orientation)
        print(f"已统一到方向: {get_curr_orient(image)}")
    return image


def _format_dicom_date(date_str: str) -> str:
    date_str = normalize_str(date_str)
    if len(date_str) == 8 and date_str.isdigit():
        return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    return date_str


def _format_dicom_time(time_str: str) -> str:
    time_str = normalize_str(time_str).split(".")[0]
    if len(time_str) >= 6 and time_str[:6].isdigit():
        return f"{time_str[:2]}:{time_str[2:4]}:{time_str[4:6]}"
    return time_str


def _build_datetime_display(study_date: str, study_time: str) -> str:
    d = _format_dicom_date(study_date)
    t = _format_dicom_time(study_time)
    if d and t:
        return f"{d} {t}"
    return d or t


def _safe_person_name(x) -> str:
    try:
        return str(x).replace("^", "")
    except Exception:
        return normalize_str(x)


def _extract_basic_info_from_dicom_file(dicom_path: str) -> Dict:
    ds = pydicom.dcmread(dicom_path, stop_before_pixels=True, force=True)

    patient_name = _safe_person_name(safe_get(ds, "PatientName", ""))
    patient_sex = normalize_str(safe_get(ds, "PatientSex", ""))
    patient_age = normalize_str(safe_get(ds, "PatientAge", ""))
    patient_id = normalize_str(safe_get(ds, "PatientID", ""))
    accession_number = normalize_str(safe_get(ds, "AccessionNumber", ""))
    study_id = normalize_str(safe_get(ds, "StudyID", ""))
    admission_id = normalize_str(safe_get(ds, "AdmissionID", ""))
    visit_id = normalize_str(safe_get(ds, "VisitID", ""))
    other_patient_ids = normalize_str(safe_get(ds, "OtherPatientIDs", ""))
    requesting_service = normalize_str(safe_get(ds, "RequestingService", ""))
    requested_procedure_description = normalize_str(safe_get(ds, "RequestedProcedureDescription", ""))
    study_description = normalize_str(safe_get(ds, "StudyDescription", ""))
    institution_name = normalize_str(safe_get(ds, "InstitutionName", ""))
    referring_physician_name = _safe_person_name(safe_get(ds, "ReferringPhysicianName", ""))
    admitting_diagnoses_description = normalize_str(safe_get(ds, "AdmittingDiagnosesDescription", ""))
    clinical_trial_protocol_id = normalize_str(safe_get(ds, "ClinicalTrialProtocolID", ""))

    study_date = normalize_str(safe_get(ds, "StudyDate", ""))
    study_time = normalize_str(safe_get(ds, "StudyTime", ""))

    return {
        "patient_name": patient_name,
        "patient_sex": patient_sex,
        "patient_age": patient_age,
        "patient_id": patient_id,
        "accession_number": accession_number,
        "study_id": study_id,
        "admission_id": admission_id,
        "visit_id": visit_id,
        "other_patient_ids": other_patient_ids,
        "requesting_service": requesting_service,
        "requested_procedure_description": requested_procedure_description,
        "study_description": study_description,
        "institution_name": institution_name,
        "referring_physician_name": referring_physician_name,
        "admitting_diagnoses_description": admitting_diagnoses_description,
        "clinical_trial_protocol_id": clinical_trial_protocol_id,
        "study_date": study_date,
        "study_time": study_time,
        "study_date_display": _format_dicom_date(study_date),
        "study_time_display": _format_dicom_time(study_time),
        "study_datetime_display": _build_datetime_display(study_date, study_time),
    }


def scan_series(case_root_dir: str) -> List[Dict]:
    dicom_files = collect_all_dicom_files(case_root_dir)
    if not dicom_files:
        raise RuntimeError(f"未在目录中找到 DICOM 文件: {case_root_dir}")

    series_map = defaultdict(list)
    series_meta = {}

    for fp in dicom_files:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
        except Exception:
            continue

        series_uid = normalize_str(safe_get(ds, "SeriesInstanceUID", ""))
        if not series_uid:
            continue

        series_map[series_uid].append(fp)

        if series_uid not in series_meta:
            series_meta[series_uid] = {
                "series_instance_uid": series_uid,
                "series_number": safe_get(ds, "SeriesNumber", None),
                "series_description": normalize_str(safe_get(ds, "SeriesDescription", "")),
                "protocol_name": normalize_str(safe_get(ds, "ProtocolName", "")),
                "modality": normalize_str(safe_get(ds, "Modality", "")),
                "image_type": [str(x) for x in safe_get(ds, "ImageType", [])] if safe_get(ds, "ImageType", None) else [],
                "acquisition_time": normalize_str(safe_get(ds, "AcquisitionTime", "")),
                "study_date": normalize_str(safe_get(ds, "StudyDate", "")),
                "study_time": normalize_str(safe_get(ds, "StudyTime", "")),
                "patient_name": _safe_person_name(safe_get(ds, "PatientName", "")),
                "patient_sex": normalize_str(safe_get(ds, "PatientSex", "")),
                "patient_age": normalize_str(safe_get(ds, "PatientAge", "")),
                "patient_id": normalize_str(safe_get(ds, "PatientID", "")),
                "accession_number": normalize_str(safe_get(ds, "AccessionNumber", "")),
                "study_description": normalize_str(safe_get(ds, "StudyDescription", "")),
                "slice_thickness": safe_get(ds, "SliceThickness", None),
                "spacing_between_slices": safe_get(ds, "SpacingBetweenSlices", None),
                "pixel_spacing": list(safe_get(ds, "PixelSpacing", [])) if safe_get(ds, "PixelSpacing", None) else [],
                "contrast_bolus_agent": normalize_str(safe_get(ds, "ContrastBolusAgent", "")),
                "contrast_bolus_route": normalize_str(safe_get(ds, "ContrastBolusRoute", "")),
                "contrast_bolus_volume": safe_get(ds, "ContrastBolusVolume", None),
                "contrast_flow_rate": safe_get(ds, "ContrastFlowRate", None),
                "rows": safe_get(ds, "Rows", None),
                "columns": safe_get(ds, "Columns", None),
                "instance_number_example": safe_get(ds, "InstanceNumber", None),
                "example_file": fp,
                "series_dir": os.path.dirname(fp),
            }

    series_list = []
    for uid, files in series_map.items():
        meta = dict(series_meta[uid])
        meta["num_files"] = len(files)
        meta["files"] = files
        meta["slice_thickness_float"] = to_float(meta.get("slice_thickness", None), None)
        meta["series_number_int"] = to_int(meta.get("series_number", None), None)
        meta["orientation_tag"] = get_orientation_tag(meta)

        text = f"{meta.get('series_description', '')} {meta.get('protocol_name', '')}"
        meta["has_exclude_keyword"] = contains_exclude_keyword(text)
        meta["is_thin_slice"] = is_thin_slice(meta)

        series_list.append(meta)

    def sort_key(x):
        sn = x.get("series_number_int", 999999)
        nf = x.get("num_files", 0)
        return (sn if sn is not None else 999999, -nf)

    series_list.sort(key=sort_key)
    return series_list


def extract_patient_id_from_series_list(series_list: List[Dict], fallback: str = "") -> str:
    patient_ids = set()
    for s in series_list:
        pid = normalize_str(s.get("patient_id", ""))
        if pid:
            patient_ids.add(pid)

    if len(patient_ids) == 0:
        # Some studies carry a blank/de-identified PatientID tag (0010,0020). The cohort folder is
        # named by the PatientID (set by the pancreas sort), so use it instead of crashing the case.
        fb = normalize_str(fallback)
        if fb:
            print(f"[patient-id] DICOM PatientID tag empty; using folder-name fallback: {fb}", flush=True)
            return fb
        raise RuntimeError("未能从 DICOM 中提取 PatientID。")
    if len(patient_ids) > 1:
        raise RuntimeError(f"检测到多个不同的 PatientID: {sorted(patient_ids)}")

    return list(patient_ids)[0]


def score_series_candidate(meta: Dict, phase_name: str) -> int:
    score = 0
    if meta.get("is_thin_slice", False):
        score += 100
    else:
        score -= 200

    if meta.get("has_exclude_keyword", False):
        score -= 150
    else:
        score += 20

    orientation = meta.get("orientation_tag", "AXIAL_OR_UNKNOWN")
    if orientation == "AXIAL_OR_UNKNOWN":
        score += 10
    else:
        score -= 50

    num_files = meta.get("num_files", 0)
    if num_files >= 800:
        score += 45
    elif num_files >= 500:
        score += 40
    elif num_files >= 300:
        score += 35
    elif num_files >= 200:
        score += 30
    elif num_files >= 100:
        score += 20
    elif num_files >= 50:
        score += 10
    else:
        score -= 10

    rows = meta.get("rows", 0) or 0
    cols = meta.get("columns", 0) or 0
    if rows >= 256 and cols >= 256:
        score += 10

    thickness = meta.get("slice_thickness_float", None)
    if thickness is not None:
        if thickness < 1.5:
            score += 30
        elif thickness < 2.5:
            score += 25
        elif thickness < 3.5:
            score += 18
        elif thickness < 5.0:
            score += 8
        else:
            score -= 100

    modality = normalize_str(meta.get("modality", ""))
    if modality == "CT":
        score += 10

    image_type = [str(x).upper() for x in meta.get("image_type", [])]
    joined = " ".join(image_type)
    if "DERIVED" in joined:
        score -= 50
    if "LOCALIZER" in joined:
        score -= 80

    return score


def choose_best_series(series_list: List[Dict], target_numbers: set, phase_name: str) -> Optional[Dict]:
    matched = []
    for s in series_list:
        sn = s.get("series_number_int", None)
        if sn in target_numbers:
            item = dict(s)
            item["score"] = score_series_candidate(item, phase_name)
            matched.append(item)

    if not matched:
        return None

    thin_candidates = [x for x in matched if x.get("is_thin_slice", False)]

    if thin_candidates:
        thin_candidates.sort(key=lambda x: (x["score"], x["num_files"]), reverse=True)
        candidates = thin_candidates
    else:
        matched.sort(key=lambda x: (x["score"], x["num_files"]), reverse=True)
        candidates = matched

    print(f"\n[{phase_name}] 候选序列:")
    for c in candidates:
        print(
            f"  SeriesNumber={c.get('series_number')}, "
            f"files={c.get('num_files')}, "
            f"thickness={c.get('slice_thickness')}, "
            f"thin={c.get('is_thin_slice')}, "
            f"score={c.get('score')}, "
            f"desc={c.get('series_description')}, "
            f"dir={c.get('series_dir')}"
        )

    best = candidates[0]

    if not best.get("is_thin_slice", False):
        raise RuntimeError(
            f"{phase_name}未找到合格薄层序列。"
            f"已匹配到 SeriesNumber={best.get('series_number')}，"
            f"但 SliceThickness={best.get('slice_thickness')} mm，不满足薄层要求(<5mm)。"
        )

    print(
        f"[{phase_name}] 选中序列: "
        f"SeriesNumber={best.get('series_number')}, "
        f"files={best.get('num_files')}, "
        f"thickness={best.get('slice_thickness')}, "
        f"desc={best.get('series_description')}, "
        f"dir={best.get('series_dir')}"
    )

    return best


def sort_dicom_files_for_series(dicom_files: List[str]) -> List[str]:
    items = []
    for fp in dicom_files:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
        except Exception:
            continue

        instance_number = safe_get(ds, "InstanceNumber", None)
        ipp = safe_get(ds, "ImagePositionPatient", None)
        z = None
        if ipp is not None:
            try:
                z = float(ipp[2])
            except Exception:
                z = None

        items.append((fp, to_int(instance_number, None), z))

    if all(x[1] is not None for x in items) and len(items) > 0:
        items.sort(key=lambda x: x[1])
        return [x[0] for x in items]

    if all(x[2] is not None for x in items) and len(items) > 0:
        items.sort(key=lambda x: x[2])
        return [x[0] for x in items]

    items.sort(key=lambda x: os.path.basename(x[0]))
    return [x[0] for x in items]


def _filter_uniform_slice_size(dicom_files: List[str]) -> List[str]:
    """Keep only slices whose in-plane dimensions (Rows, Columns) match the dominant group.

    A DICOM series folder sometimes contains slices of differing sizes (a scout/localizer mixed
    in, a partial re-scan, etc.). ImageSeriesReader then crashes with "Size mismatch". We instead
    read each header, keep the largest consistent (Rows, Columns) group, and drop the outliers.
    """
    if len(dicom_files) <= 1:
        return dicom_files
    groups: Dict[Tuple[Optional[int], Optional[int]], List[str]] = defaultdict(list)
    for fp in dicom_files:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
            key = (getattr(ds, "Rows", None), getattr(ds, "Columns", None))
        except Exception:
            key = (None, None)
        groups[key].append(fp)
    # Ignore unreadable-header group when a valid one exists.
    valid = {k: v for k, v in groups.items() if k != (None, None)}
    if not valid:
        return dicom_files
    if len(valid) == 1:
        return dicom_files
    total_valid = sum(len(v) for v in valid.values())
    best_key = max(valid, key=lambda k: len(valid[k]))
    best_n = len(valid[best_key])
    size_hist = sorted(((len(v), k) for k, v in valid.items()), reverse=True)
    # Only auto-clean when there is a clear primary volume (dominant size + a few outliers).
    # If the folder is a jumble of many sizes with no clear majority (mixed/derived/non-volumetric
    # series), do NOT silently segment a degenerate subset — fail with a clear, actionable message.
    if best_n < 0.6 * total_valid or best_n < 10:
        raise RuntimeError(
            "该 DICOM 目录不是单一连贯的三维体序列（切片尺寸杂乱、无明显主序列），"
            f"共 {total_valid} 张、{len(valid)} 种尺寸，最大一组仅 {best_n} 张 {best_key}。"
            f"尺寸分布(数量,尺寸)={size_hist[:8]}。请检查序列选择/数据来源（可能混入了定位像、"
            "二次重建或多序列）。"
        )
    kept = [fp for fp in dicom_files if fp in set(valid[best_key])]
    dropped = len(dicom_files) - len(kept)
    print(
        f"[dicom-validate] slice-size mismatch: kept {len(kept)} slices of size {best_key}, "
        f"dropped {dropped} outlier(s) from sizes {[k for k in valid if k != best_key]}",
        flush=True,
    )
    return kept


def convert_series_to_nifti_from_files(
    dicom_files: List[str],
    output_path: str,
    force_target_orientation: bool = FORCE_TARGET_ORIENTATION,
    target_orientation: str = TARGET_ORIENTATION,
) -> str:
    if not dicom_files:
        raise RuntimeError("dicom_files 为空，无法转换。")

    dicom_files = sort_dicom_files_for_series(dicom_files)
    dicom_files = _filter_uniform_slice_size(dicom_files)
    if len(dicom_files) < 3:
        raise RuntimeError(
            f"有效切片过少（{len(dicom_files)}），无法重建三维体数据（可能是定位像/单帧或非体积序列）。"
        )

    print(f"\n开始用 SimpleITK 转换: {output_path}")
    print(f"本次转换 DICOM 文件数: {len(dicom_files)}")
    print(f"首个文件: {dicom_files[0]}")
    print(f"末个文件: {dicom_files[-1]}")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(dicom_files)

    try:
        image = reader.Execute()
    except Exception as e:
        raise RuntimeError(f"SimpleITK 读取 DICOM 序列失败: {e}")

    print(f"图像大小 size: {image.GetSize()}")
    print(f"图像 spacing: {image.GetSpacing()}")
    print(f"图像 origin: {image.GetOrigin()}")
    print(f"图像 direction: {image.GetDirection()}")

    # Ensure a genuine 3D volume. A 2D/single-slice result crashes downstream nnUNet with
    # "only 3d images are supported by NibabelIO"; fail here with a clear, actionable message.
    size = tuple(int(v) for v in image.GetSize())
    if image.GetDimension() != 3 or len(size) < 3 or size[2] < 3:
        raise RuntimeError(
            f"转换结果不是有效三维体数据 size={size}（切片数不足或为单帧/2D 序列），"
            f"无法用于分割。请检查该序列是否为有效的体积扫描。"
        )

    image = maybe_correct_orientation(
        image,
        force_target_orientation=force_target_orientation,
        target_orientation=target_orientation,
    )

    # CT HU (incl. rescale slope/intercept) fits int16; SimpleITK's series reader promotes to
    # int32, doubling every downstream cost (nii size, gzip, viewer .npy cache, NFS I/O, RAM).
    # Downcast to int16 when the data fits — halves file size and viewer load time. Guard the
    # rare out-of-range volume so we never silently truncate HU values.
    if image.GetPixelID() in (sitk.sitkInt32, sitk.sitkUInt32, sitk.sitkInt64, sitk.sitkUInt64):
        stats = sitk.StatisticsImageFilter()
        stats.Execute(image)
        if -32768 <= stats.GetMinimum() and stats.GetMaximum() <= 32767:
            image = sitk.Cast(image, sitk.sitkInt16)
        else:
            print(f"[preprocess] value range [{stats.GetMinimum()},{stats.GetMaximum()}] "
                  f"exceeds int16; keeping {image.GetPixelIDTypeAsString()}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sitk.WriteImage(image, output_path)

    if not os.path.exists(output_path):
        raise RuntimeError(f"NIfTI 写出失败: {output_path}")

    return output_path


def _format_dicom_number(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    text = normalize_str(value)
    if not text:
        return ""
    try:
        num = float(text)
    except Exception:
        return text
    return str(int(num)) if num.is_integer() else f"{num:g}"


def _build_contrast_injection_from_dicom(*series_items: Dict) -> str:
    source = next(
        (
            s for s in series_items
            if s and any(
                normalize_str(s.get(k, ""))
                for k in ("contrast_bolus_agent", "contrast_bolus_route", "contrast_bolus_volume", "contrast_flow_rate")
            )
        ),
        None,
    )
    if not source:
        return ""

    parts = []
    agent = normalize_str(source.get("contrast_bolus_agent", ""))
    route = normalize_str(source.get("contrast_bolus_route", ""))
    volume = _format_dicom_number(source.get("contrast_bolus_volume"))
    flow_rate = _format_dicom_number(source.get("contrast_flow_rate"))
    if agent:
        parts.append(f"对比剂：{agent}")
    if route:
        parts.append(f"给药途径：{route}")
    if volume:
        parts.append(f"剂量：{volume} mL")
    if flow_rate:
        parts.append(f"流率：{flow_rate} mL/s")
    return "，".join(parts)


def _build_exam_technique(selected_a: Dict, selected_v: Dict) -> str:
    if not selected_a and not selected_v:
        return ""

    base = selected_a if selected_a else selected_v
    thickness = normalize_str(base.get("slice_thickness", ""))
    spacing_between_slices = normalize_str(base.get("spacing_between_slices", ""))
    contrast_injection = _build_contrast_injection_from_dicom(selected_a, selected_v)

    parts = ["扫描范围上腹部"]
    if thickness or spacing_between_slices:
        parts.append(f"扫描层厚/层间距 {thickness or ''}mm/{spacing_between_slices or ''}mm")
    parts.append("平扫+团注动态增强")
    if contrast_injection:
        parts.append(f"对比剂注射方案：{contrast_injection}")
    parts.append("MPR/MPVR/MIP/VR 重建")
    return "，".join(parts)


def build_case_meta(patient_id: str, case_root_dir: str, selected_a: Dict, selected_v: Dict) -> Dict:
    base_series = selected_a if selected_a is not None else selected_v
    basic_info = _extract_basic_info_from_dicom_file(base_series["example_file"]) if base_series else {}

    meta = {
        "patient_id": patient_id,
        "case_root_dir": case_root_dir,
        **basic_info,
        "force_target_orientation": FORCE_TARGET_ORIENTATION,
        "target_orientation": TARGET_ORIENTATION if FORCE_TARGET_ORIENTATION else None,
        "exam_name": pick_first_meaningful_meta(
            basic_info.get("requested_procedure_description"),
            basic_info.get("study_description"),
            selected_a.get("series_description", "") if selected_a else "",
            selected_a.get("protocol_name", "") if selected_a else "",
            selected_v.get("series_description", "") if selected_v else "",
            selected_v.get("protocol_name", "") if selected_v else "",
        ),
        "clinical_diagnosis": basic_info.get("admitting_diagnoses_description", ""),
        "exam_technique": _build_exam_technique(selected_a, selected_v),
        "report_header": {
            "hospital_title": (basic_info.get("institution_name", "") + "影像诊断报告") if basic_info.get("institution_name", "") else "影像诊断报告",
            "name": basic_info.get("patient_name", ""),
            "checkup_no": "",
            "image_no": patient_id,
            "sex": basic_info.get("patient_sex", ""),
            "outpatient_no": basic_info.get("accession_number", "") or basic_info.get("study_id", ""),
            "department": basic_info.get("requesting_service", ""),
            "age": basic_info.get("patient_age", ""),
            "inpatient_no": basic_info.get("admission_id", "") or basic_info.get("visit_id", "") or basic_info.get("other_patient_ids", ""),
            "bed_no": "",
            "exam_time": basic_info.get("study_date_display", "") or basic_info.get("study_datetime_display", ""),
            "clinical_diagnosis": basic_info.get("admitting_diagnoses_description", ""),
            "exam_name": pick_first_meaningful_meta(
                basic_info.get("requested_procedure_description"),
                basic_info.get("study_description"),
                selected_a.get("series_description", "") if selected_a else "",
                selected_a.get("protocol_name", "") if selected_a else "",
                selected_v.get("series_description", "") if selected_v else "",
                selected_v.get("protocol_name", "") if selected_v else "",
            ),
            "exam_technique": _build_exam_technique(selected_a, selected_v),
        },
        "arterial_series": {
            "series_number": selected_a.get("series_number", None) if selected_a else None,
            "series_description": selected_a.get("series_description", "") if selected_a else "",
            "protocol_name": selected_a.get("protocol_name", "") if selected_a else "",
            "acquisition_time": selected_a.get("acquisition_time", "") if selected_a else "",
            "slice_thickness": selected_a.get("slice_thickness", None) if selected_a else None,
            "spacing_between_slices": selected_a.get("spacing_between_slices", None) if selected_a else None,
            "pixel_spacing": selected_a.get("pixel_spacing", []) if selected_a else [],
            "num_files": selected_a.get("num_files", 0) if selected_a else 0,
            "series_instance_uid": selected_a.get("series_instance_uid", "") if selected_a else "",
            "series_dir": selected_a.get("series_dir", "") if selected_a else "",
            "is_thin_slice": selected_a.get("is_thin_slice", False) if selected_a else False,
        },
        "venous_series": {
            "series_number": selected_v.get("series_number", None) if selected_v else None,
            "series_description": selected_v.get("series_description", "") if selected_v else "",
            "protocol_name": selected_v.get("protocol_name", "") if selected_v else "",
            "acquisition_time": selected_v.get("acquisition_time", "") if selected_v else "",
            "slice_thickness": selected_v.get("slice_thickness", None) if selected_v else None,
            "spacing_between_slices": selected_v.get("spacing_between_slices", None) if selected_v else None,
            "pixel_spacing": selected_v.get("pixel_spacing", []) if selected_v else [],
            "num_files": selected_v.get("num_files", 0) if selected_v else 0,
            "series_instance_uid": selected_v.get("series_instance_uid", "") if selected_v else "",
            "series_dir": selected_v.get("series_dir", "") if selected_v else "",
            "is_thin_slice": selected_v.get("is_thin_slice", False) if selected_v else False,
        }
    }
    return meta


def save_json(data: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def process_case_dicom_from_case_root(
    case_root_dir: str,
    image_output_root: str,
    meta_output_root: str,
    debug_output_root: Optional[str] = None,
) -> Tuple[str, str, str, Dict]:
    print("=" * 100)
    print(f"开始处理病例总目录: {case_root_dir}")

    if not os.path.exists(case_root_dir):
        raise FileNotFoundError(f"病例目录不存在: {case_root_dir}")

    series_list = scan_series(case_root_dir)

    print("\n扫描到的全部序列:")
    for s in series_list:
        print(
            f"  SeriesNumber={s.get('series_number')}, "
            f"files={s.get('num_files')}, "
            f"thickness={s.get('slice_thickness')}, "
            f"thin={s.get('is_thin_slice')}, "
            f"desc={s.get('series_description')}, "
            f"dir={s.get('series_dir')}"
        )

    patient_id = extract_patient_id_from_series_list(series_list)
    print(f"\n提取到 PatientID: {patient_id}")

    selected_a = choose_best_series(series_list, A_SERIES_NUMBERS, "A期")
    selected_v = choose_best_series(series_list, V_SERIES_NUMBERS, "V期")

    if selected_a is None:
        raise RuntimeError("未识别到A期序列（SeriesNumber 应为 302/303）")
    if selected_v is None:
        raise RuntimeError("未识别到V期序列（SeriesNumber 应为 402/403）")

    image_case_dir = os.path.join(image_output_root, patient_id)
    os.makedirs(image_case_dir, exist_ok=True)

    image_a_path = os.path.join(image_case_dir, "Image_A.nii.gz")
    image_v_path = os.path.join(image_case_dir, "Image_V.nii.gz")

    image_a_path = convert_series_to_nifti_from_files(selected_a["files"], image_a_path)
    image_v_path = convert_series_to_nifti_from_files(selected_v["files"], image_v_path)

    case_meta = build_case_meta(patient_id, case_root_dir, selected_a, selected_v)

    meta_path = os.path.join(meta_output_root, patient_id, "dicom_meta.json")
    save_json(case_meta, meta_path)

    if debug_output_root is not None:
        debug_path = os.path.join(debug_output_root, patient_id, "all_series_debug.json")
        debug_data = {
            "patient_id": patient_id,
            "case_root_dir": case_root_dir,
            "thin_slice_rule": f"SliceThickness < {THIN_SLICE_MAX_MM} mm",
            "arterial_rule": sorted(list(A_SERIES_NUMBERS)),
            "venous_rule": sorted(list(V_SERIES_NUMBERS)),
            "force_target_orientation": FORCE_TARGET_ORIENTATION,
            "target_orientation": TARGET_ORIENTATION if FORCE_TARGET_ORIENTATION else None,
            "selected_arterial_series_number": selected_a.get("series_number"),
            "selected_arterial_series_uid": selected_a.get("series_instance_uid"),
            "selected_venous_series_number": selected_v.get("series_number"),
            "selected_venous_series_uid": selected_v.get("series_instance_uid"),
            "series_list": series_list
        }
        save_json(debug_data, debug_path)

    print("\n输出文件:")
    print(f"  PatientID: {patient_id}")
    print(f"  A期NIfTI: {image_a_path}")
    print(f"  V期NIfTI: {image_v_path}")
    print(f"  元信息JSON: {meta_path}")
    if debug_output_root is not None:
        print(f"  调试JSON: {os.path.join(debug_output_root, patient_id, 'all_series_debug.json')}")

    print("=" * 100)
    return patient_id, image_a_path, image_v_path, case_meta


def batch_process_all_cases(
    dicom_root: str,
    image_output_root: str,
    meta_output_root: str,
    debug_output_root: Optional[str] = None,
):
    if not os.path.exists(dicom_root):
        raise FileNotFoundError(f"DICOM根目录不存在: {dicom_root}")

    case_dirs = [
        os.path.join(dicom_root, name)
        for name in os.listdir(dicom_root)
        if os.path.isdir(os.path.join(dicom_root, name))
    ]
    case_dirs.sort()

    print(f"共发现 {len(case_dirs)} 个病例总目录")

    for idx, case_root_dir in enumerate(case_dirs, 1):
        print(f"\n\n########## [{idx}/{len(case_dirs)}] ##########")
        try:
            process_case_dicom_from_case_root(
                case_root_dir=case_root_dir,
                image_output_root=image_output_root,
                meta_output_root=meta_output_root,
                debug_output_root=debug_output_root,
            )
        except Exception as e:
            print(f"处理失败: {case_root_dir}")
            print(f"错误信息: {e}")


if __name__ == "__main__":
    case_root_dir = r"./data\DICOM\EXAMPLE_CASE_001"
    image_output_root = r"./data\Image"
    meta_output_root = r"./data\Meta"
    debug_output_root = r"./data\Debug"

    process_case_dicom_from_case_root(
        case_root_dir=case_root_dir,
        image_output_root=image_output_root,
        meta_output_root=meta_output_root,
        debug_output_root=debug_output_root,
    )
