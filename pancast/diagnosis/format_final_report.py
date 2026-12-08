import re
from typing import Dict, Optional


PLACEHOLDER_TEXTS = {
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


def _clean_text(x) -> str:
    if x is None:
        return ""
    return str(x).strip()



def _normalize_for_compare(x: str) -> str:
    return _clean_text(x).replace("_", " ").replace("-", " ").upper()



def _is_placeholder_text(x: str) -> bool:
    s = _normalize_for_compare(x)
    if not s:
        return True
    if s in PLACEHOLDER_TEXTS:
        return True
    if s.startswith("SCHED PROC"):
        return True
    if s.startswith("REQ PROC"):
        return True
    if s.startswith("REQ PROCEDURE") and len(s.split()) <= 4:
        return True
    if s.startswith("REQUESTED PROCEDURE") and len(s.split()) <= 4:
        return True
    return False



def _clean_hospital_field(x) -> str:
    s = _clean_text(x)
    if _is_placeholder_text(s):
        return ""
    return s



def _format_meta_value(x) -> str:
    x = _clean_text(x)
    return x if x else ""



def _pick_first_nonempty(*values) -> str:
    for v in values:
        v = _clean_text(v)
        if v:
            return v
    return ""



def _pick_first_meaningful(*values) -> str:
    for v in values:
        v = _clean_hospital_field(v)
        if v:
            return v
    return ""



def _normalize_sex(sex: str) -> str:
    sex = _clean_text(sex).upper()
    mapping = {
        "M": "男",
        "MALE": "男",
        "男": "男",
        "F": "女",
        "FEMALE": "女",
        "女": "女",
        "O": "其他",
        "OTHER": "其他",
    }
    return mapping.get(sex, _clean_text(sex))



def _normalize_age(age: str) -> str:
    age = _clean_text(age).upper()
    if not age:
        return ""

    if age.endswith("Y") and age[:-1].isdigit():
        return f"{int(age[:-1])}岁"
    if age.isdigit():
        return f"{int(age)}岁"
    if "岁" in age:
        return age
    return _clean_text(age)



def _looks_like_exam_no(x: str) -> bool:
    s = _clean_text(x)
    return bool(re.match(r'^[Pp][A-Za-z0-9]+$', s))


def _looks_like_inpatient_no(x: str) -> bool:
    s = _clean_text(x)
    return bool(re.match(r'^[Zz][A-Za-z0-9]+$', s))


def _pick_exam_no(*values) -> str:
    for v in values:
        s = _clean_text(v)
        if s and _looks_like_exam_no(s):
            return s
    for v in values:
        s = _clean_text(v)
        if s:
            return s
    return ""


def _pick_inpatient_no(*values) -> str:
    for v in values:
        s = _clean_text(v)
        if s and _looks_like_inpatient_no(s):
            return s
    for v in values:
        s = _clean_text(v)
        if s:
            return s
    return ""


def _normalize_exam_date(x: str) -> str:
    s = _clean_text(x)
    if not s:
        return ""
    m = re.match(r'^(\d{4}-\d{2}-\d{2})', s)
    if m:
        return m.group(1)
    m = re.match(r'^(\d{8})$', s)
    if m:
        raw = m.group(1)
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    return s



def _build_header_fields(case_meta: Optional[Dict]) -> Dict:
    case_meta = case_meta or {}
    report_header = case_meta.get("report_header", {}) or {}

    patient_id = _clean_text(case_meta.get("patient_id", ""))
    accession_number = _clean_text(case_meta.get("accession_number", ""))
    study_id = _clean_text(case_meta.get("study_id", ""))

    clinical_diagnosis = _pick_first_meaningful(
        report_header.get("clinical_diagnosis"),
        case_meta.get("clinical_diagnosis", ""),
        case_meta.get("admitting_diagnoses_description", ""),
    ) or "/"

    exam_name = _pick_first_meaningful(
        report_header.get("exam_name"),
        case_meta.get("exam_name", ""),
        case_meta.get("requested_procedure_description", ""),
        case_meta.get("study_description", ""),
    )

    return {
        "hospital_title": _pick_first_meaningful(
            report_header.get("hospital_title"),
            case_meta.get("institution_name"),
            "影像诊断报告",
        ) or "影像诊断报告",
        "姓名": _pick_first_meaningful(report_header.get("name"), case_meta.get("patient_name")),
        "体检号": _pick_first_meaningful(report_header.get("checkup_no")),
        "影像号": patient_id,
        "性别": _normalize_sex(_pick_first_nonempty(report_header.get("sex"), case_meta.get("patient_sex", ""))),
        "检查号": _pick_exam_no(
            report_header.get("outpatient_no"),
            accession_number,
            study_id,
        ),
        "开单科室": _pick_first_meaningful(
            report_header.get("department"),
            case_meta.get("requesting_service", ""),
        ),
        "年龄": _normalize_age(_pick_first_nonempty(report_header.get("age"), case_meta.get("patient_age", ""))),
        "住院号": _pick_inpatient_no(
            report_header.get("inpatient_no"),
            case_meta.get("admission_id", ""),
            case_meta.get("visit_id", ""),
            case_meta.get("other_patient_ids", ""),
            study_id,
        ),
        "床号": _pick_first_meaningful(report_header.get("bed_no"), case_meta.get("bed_no", "")),
        "检查时间": _normalize_exam_date(_pick_first_nonempty(report_header.get("exam_time"), case_meta.get("study_datetime_display", ""))),
        "临床诊断": clinical_diagnosis,
        "检查名称": exam_name,
        "检查技术": _pick_first_meaningful(report_header.get("exam_technique"), case_meta.get("exam_technique", "")),
    }



def format_final_report(description_text, impression_text, case_meta: Optional[Dict] = None):
    description_text = _clean_text(description_text)
    impression_text = _clean_text(impression_text)

    fields = _build_header_fields(case_meta)
    title = fields.pop("hospital_title", "影像诊断报告")

    lines = [title]
    lines.append("=" * max(16, len(title)))
    lines.append(
        f"姓名：{_format_meta_value(fields['姓名'])}    体检号：{_format_meta_value(fields['体检号'])}    影像号：{_format_meta_value(fields['影像号'])}"
    )
    lines.append(
        f"性别：{_format_meta_value(fields['性别'])}    检查号：{_format_meta_value(fields['检查号'])}    开单科室：{_format_meta_value(fields['开单科室'])}"
    )
    lines.append(
        f"年龄：{_format_meta_value(fields['年龄'])}    住院号：{_format_meta_value(fields['住院号'])}    床号：{_format_meta_value(fields['床号'])}"
    )
    lines.append(f"检查时间：{_format_meta_value(fields['检查时间'])}")
    lines.append("")
    lines.append(f"临床诊断    {_format_meta_value(fields['临床诊断']) or '/'}")
    lines.append(f"检查名称    {_format_meta_value(fields['检查名称'])}")
    lines.append(f"检查技术    {_format_meta_value(fields['检查技术'])}")
    lines.append("")
    lines.append("放射学表现")
    lines.append(description_text)
    lines.append("")
    lines.append("放射学诊断")
    lines.append(impression_text)

    return "\n".join(lines).strip() + "\n"
