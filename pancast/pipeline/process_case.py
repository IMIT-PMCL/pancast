import json
import os
import time
from tqdm import tqdm

from config.paths import STRUCTURED_DIR, DEBUG_DIR, TEXT_DIR, META_DIR
from data_io.load_case import load_case
from data_io.validate_case import validate_case

from features.lesion_features import extract_lesion_features
from features.location_features import extract_location_features
from features.density_features import extract_density_features
from features.boundary_features import extract_boundary_features
from features.relation_features import extract_relation_features
from features.upstream_atrophy_features import extract_upstream_atrophy_features
from features.vessel_features import extract_vessel_features
from features.vessel_contact_angle import extract_vessel_contact_angle_features
from features.stenosis_features import extract_stenosis_features
from features.arterial_variant_features import extract_arterial_variant_features

from rules.vessel_rules import merge_vessel_rule_features

from report.build_structured_report import build_structured_report
from report.build_text_report import build_text_report

from rag.retriever import retrieve_all
from diagnosis.generate_diagnosis_opinion import generate_diagnosis_opinion
from diagnosis.extra_pancreatic_kimi_refiner import (
    refine_extra_pancreatic_section,
    replace_extra_pancreatic_section,
)
from diagnosis.format_final_report import format_final_report
from extra_pancreatic_predictor import predict_extra_pancreatic_findings
from ln_station_rules import infer_ln_station_by_rules


def _shorten_text(text: str, max_len: int = 120) -> str:
    text = str(text or "").strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _log_step_time(step_name: str, start_time: float, step_times: dict):
    elapsed = time.perf_counter() - start_time
    step_times[step_name] = round(elapsed, 2)
    print(f"[耗时] {step_name}: {elapsed:.2f}s")


def _load_case_meta(case_id: str):
    meta_path = META_DIR / case_id / "dicom_meta.json"
    if not meta_path.exists():
        print(f"[警告] 未找到 DICOM 元信息文件: {meta_path}")
        return {}, str(meta_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f), str(meta_path)


def process_case(case_id):
    total_start = time.perf_counter()
    step_times = {}

    pbar = tqdm(total=14, desc=f"处理病例 {case_id}", ncols=100)

    pbar.set_postfix_str("读取数据")
    t0 = time.perf_counter()
    case_data = load_case(case_id)
    case_meta, case_meta_path = _load_case_meta(case_id)
    _log_step_time("读取数据", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("质控检查")
    t0 = time.perf_counter()
    qc_result = validate_case(case_data)
    _log_step_time("质控检查", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("病灶/位置/密度/边界特征")
    t0 = time.perf_counter()
    lesion_features = extract_lesion_features(case_data)
    location_features = extract_location_features(case_data)
    density_features = extract_density_features(case_data)
    boundary_features = extract_boundary_features(case_data)
    relation_features = extract_relation_features(case_data)
    upstream_atrophy_features = extract_upstream_atrophy_features(case_data)
    _log_step_time("病灶/位置/密度/边界特征", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("血管特征")
    t0 = time.perf_counter()
    vessel_features = extract_vessel_features(case_data)
    _log_step_time("血管特征", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("血管接触角度")
    t0 = time.perf_counter()
    angle_features = extract_vessel_contact_angle_features(case_data, vessel_features=vessel_features)
    _log_step_time("血管接触角度", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("血管狭窄")
    t0 = time.perf_counter()
    stenosis_features = extract_stenosis_features(case_data, vessel_features)
    _log_step_time("血管狭窄", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("融合血管规则")
    t0 = time.perf_counter()
    vessel_rule_features = merge_vessel_rule_features(
        vessel_features=vessel_features,
        angle_features=angle_features,
        stenosis_features=stenosis_features
    )
    _log_step_time("融合血管规则", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("肝动脉变异")
    t0 = time.perf_counter()
    arterial_variant_features = extract_arterial_variant_features(case_data)
    _log_step_time("肝动脉变异", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("Qwen-VL+LoRA胰外识别")
    t0 = time.perf_counter()
    image_v_path = case_data["image_V"]["path"] if case_data.get("image_V") is not None else None
    extra_pancreatic_predictions = predict_extra_pancreatic_findings(image_v_path)
    _log_step_time("Qwen-VL+LoRA胰外识别", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("LN站位规则")
    t0 = time.perf_counter()
    enable_ln_station = (
        os.environ.get("REPORT_ENABLE_LN_STATION_RULES", os.environ.get("ENABLE_LN_STATION", "0"))
        .strip()
        .lower()
        in {"1", "true", "yes", "y"}
    )
    if enable_ln_station:
        ln_station_result = infer_ln_station_by_rules(case_data)
        _log_step_time("LN站位规则", t0, step_times)
    else:
        ln_station_result = {
            "available": False,
            "stations": [],
            "candidate_count": 0,
            "error": "LN站位规则已默认跳过；如需启用，请在运行前设置环境变量 REPORT_ENABLE_LN_STATION_RULES=1。",
            "skipped": True,
        }
        _log_step_time("LN站位规则(已跳过)", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("生成结构化报告")
    t0 = time.perf_counter()
    structured_report = build_structured_report(
        case_data=case_data,
        qc_result=qc_result,
        lesion_features=lesion_features,
        location_features=location_features,
        density_features=density_features,
        boundary_features=boundary_features,
        relation_features=relation_features,
        upstream_atrophy_features=upstream_atrophy_features,
        vessel_features=vessel_features,
        stenosis_features=stenosis_features,
        vessel_rule_features=vessel_rule_features,
        arterial_variant_features=arterial_variant_features,
        extra_pancreatic_predictions=extra_pancreatic_predictions,
        ln_station_result=ln_station_result,
    )
    _log_step_time("生成结构化报告", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("生成影像描述")
    t0 = time.perf_counter()
    text_report = build_text_report(structured_report)
    extra_section_refine = refine_extra_pancreatic_section(
        description_text=text_report,
        extra_pancreatic_predictions=extra_pancreatic_predictions,
    )
    text_report = replace_extra_pancreatic_section(
        text_report,
        extra_section_refine.get("section_text"),
    )
    _log_step_time("生成影像描述", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("RAG 检索")
    t0 = time.perf_counter()
    rag_result = retrieve_all(
        text_report,
        guideline_top_k=3,
        example_top_k=3
    )
    _log_step_time("RAG 检索", t0, step_times)
    pbar.update(1)

    pbar.set_postfix_str("生成诊断意见")
    t0 = time.perf_counter()
    diag_result = generate_diagnosis_opinion(
        description_text=text_report,
        guideline_items=rag_result["guideline_hits"],
        example_items=rag_result["example_hits"],
        use_llm=True,
        extra_pancreatic_predictions=extra_pancreatic_predictions,
    )
    _log_step_time("生成诊断意见", t0, step_times)

    impression_text = diag_result["opinion_text"]
    warnings = diag_result["warnings"]

    t0 = time.perf_counter()
    final_report = format_final_report(
        description_text=text_report,
        impression_text=impression_text,
        case_meta=case_meta,
    )
    _log_step_time("拼接最终报告", t0, step_times)

    print("\n===== 当前病例 query_features =====")
    print(rag_result.get("query_features", {}))

    print("\n===== 命中的历史病例 case_id =====")
    for x in rag_result.get("example_hits", []):
        print(x.get("case_id", ""))

    print("\n===== 命中的历史病例诊断意见 =====")
    for x in rag_result.get("example_hits", []):
        print(x.get("diagnosis_text", ""))

    print("\n===== 命中的历史病例影像描述摘要 =====")
    for x in rag_result.get("example_hits", []):
        print(_shorten_text(x.get("description_text", ""), max_len=120))

    pbar.set_postfix_str("保存结果")
    t0 = time.perf_counter()

    out_json = STRUCTURED_DIR / f"{case_id}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(structured_report, f, ensure_ascii=False, indent=2)

    out_txt = TEXT_DIR / f"{case_id}.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(final_report)

    debug_obj = {
        "case_meta_path": case_meta_path,
        "case_meta": case_meta,
        "step_times": step_times,
        "lesion_features": lesion_features,
        "location_features": location_features,
        "density_features": density_features,
        "boundary_features": boundary_features,
        "relation_features": relation_features,
        "upstream_atrophy_features": upstream_atrophy_features,
        "vessel_features": vessel_features,
        "angle_features": angle_features,
        "stenosis_features": stenosis_features,
        "vessel_rule_features": vessel_rule_features,
        "arterial_variant_features": arterial_variant_features,
        "extra_pancreatic_predictions": extra_pancreatic_predictions,
        "extra_pancreatic_kimi_refine": extra_section_refine,
        "ln_station_result": ln_station_result,
        "rag_result": rag_result,
        "query_features": rag_result.get("query_features", {}),
        "retrieved_example_case_ids": [
            x.get("case_id", "") for x in rag_result.get("example_hits", [])
        ],
        "retrieved_example_diagnosis_texts": [
            x.get("diagnosis_text", "") for x in rag_result.get("example_hits", [])
        ],
        "retrieved_example_description_summaries": [
            _shorten_text(x.get("description_text", ""), max_len=120)
            for x in rag_result.get("example_hits", [])
        ],
        "diagnosis_result": {
            "opinion_text": impression_text,
            "warnings": warnings,
            "guideline_context": diag_result.get("guideline_context", ""),
            "example_context": diag_result.get("example_context", ""),
            "extra_pancreatic_context": diag_result.get("extra_pancreatic_context", ""),
            "user_prompt": diag_result.get("user_prompt", ""),
            "llm_error": diag_result.get("llm_error", "")
        }
    }

    debug_json = DEBUG_DIR / f"{case_id}_features.json"
    with open(debug_json, "w", encoding="utf-8") as f:
        json.dump(debug_obj, f, ensure_ascii=False, indent=2)

    _log_step_time("保存结果", t0, step_times)

    total_elapsed = time.perf_counter() - total_start
    step_times["总耗时"] = round(total_elapsed, 2)

    print("\n===== 各步骤耗时汇总 =====")
    for k, v in step_times.items():
        print(f"{k}: {v:.2f}s")

    pbar.update(1)
    pbar.close()

    return structured_report, text_report, impression_text, final_report
