from copy import deepcopy


REPORT_SCHEMA = {
    "case_info": {
        "case_id": None,
        "image_a_path": None,
        "image_v_path": None,
        "has_image_a": None,
        "has_image_v": None,
        "has_tumor_a": None,
        "has_tumor_v": None,
        "data_valid": None,
        "warnings": [],
        # QC safety gate (tumor-seg recall is imperfect; see 2026-09-27 audit):
        "review_required": None,   # True when the case must be seen by a radiologist
        "review_reason": None,
        "qc_flags": []
    },
    "lesion": {
        "present": None,
        "lesion_type": None,
        "solid_cystic": None,
        "density": None,
        "boundary": None,
        "location_code": None,
        "location_text": None,
        "long_diameter_cm": None,
        "short_diameter_cm": None,
        "volume_ml": None,
        "enhancement_pattern": None,
        "image_phase_for_primary_measurement": None
    },
    "pancreas": {
        "pancreas_volume_ml_a": None,
        "pancreas_volume_ml_v": None,
        "upstream_parenchyma_atrophy": None,
        "upstream_atrophy_assessable": None,
        "upstream_thickness_mm": None,
        "downstream_thickness_mm": None,
        "atrophy_ratio": None,
        "upstream_volume_per_cm_ml": None,
        "downstream_volume_per_cm_ml": None,
        "pancreatic_duct_status": None,
        "pancreatic_duct_upstream_dilation": None,
        "pancreatic_duct_text": None
    },
    "artery": {
        "SMA": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None},
        "CA": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None},
        "CHA": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None},
        "SA": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None},
        "arterial_variant": {
            "available": False,
            "variant_status": None,
            "display_in_text": False,
            "report_text": "",
            "structured_text": "",
            "origin_assessments": {},
            "variants": [],
            "warnings": [],
            "thresholds": {}
        }
    },
    "vein": {
        "PV": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None},
        "SMV": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None},
        "SV": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None},
        "Confluence": {"status": None, "contact": None, "contact_ratio": None, "min_distance_mm": None, "stenosis_grade": None}
    },
    "adjacent_organs": {
        "duodenum": {"status": None, "distance_mm": None, "contact": None},
        "stomach": {"status": None, "distance_mm": None, "contact": None},
        "liver": {"status": None, "distance_mm": None, "contact": None},
        "spleen": {"status": None, "distance_mm": None, "contact": None},
        "gallbladder": {"status": None, "distance_mm": None, "contact": None}
    },
    "gallbladder": {
        "volume_ml_a": None,
        "volume_ml_v": None,
        "enlarged": None,
        "status_text": None
    },
    "other_findings": {
        "lymph_nodes": "未知",
        "liver_lesion": "未知",
        "kidney_lesion": "未知",
        "adrenal_status": "未知",
        "bile_duct_status": None,
        "bile_duct_upstream_dilation": None,
        "bile_duct_text": None,
        "extra_pancreatic_predictions": {
            "available": False,
            "method": None,
            "model": None,
            "ollama_base_url": None,
            "label_liver_mets": {"prob": None, "pred": 0, "threshold": None, "text": None},
            "label_ln": {"prob": None, "pred": 0, "threshold": None, "text": None},
            "label_ascites": {"prob": None, "pred": 0, "threshold": None, "text": None},
            "pancreatic_duct": {"prob": None, "pred": 0, "threshold": None, "status": None, "upstream_dilation": None, "text": None},
            "bile_duct": {"prob": None, "pred": 0, "threshold": None, "status": None, "upstream_dilation": None, "text": None},
            "extra_items": [],
            "rejected_extra_items": [],
            "mask_fallback": {},
            "quality_notes": [],
            "montage_paths": [],
            "mask_info": {},
            "raw_response": None,
            "llm_json": {},
            "error": ""
        },
        "remarks": []
    }
}


def get_empty_schema():
    return deepcopy(REPORT_SCHEMA)
