# PANCAST: Clinician-Supervised Multi-Agent Workflow for Preoperative Pancreatic CT Staging

**PANCAST** (*PANcreatic CAncer Structured Triage*) is a clinician-supervised multi-agent computational workflow for standardized preoperative CT vascular staging, curved planar vessel visualization, and structured reporting in pancreatic ductal adenocarcinoma (PDAC).

> **Academic & Non-Commercial Research Use Only.** Licensed under the **PolyForm Noncommercial License 1.0.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for clinical safety boundaries and excluded institutional data. PANCAST is not a medical device; all outputs require radiologist verification.

## Core Architecture

1. **Image-Quality Verification (`dicom_preprocess.py`, `dicom_llm_preprocess.py`):** Selects and verifies the arterial and portal venous series and canonical orientation.
2. **3D Anatomical Segmentation (`totalsegmentator_runner.py`, `vessel_seg.py`):** Combines TotalSegmentator organ/vessel priors with dual-phase nnU-Net v2 tumor and eight-vessel masks.
3. **Quantitative 3D Vascular Geometry & Visualization (`pancast/features/`, `pancast/rules/`, `pancast/visualization/`):**
   - Physical **2.0-mm outer-surface tumor–vessel distance threshold** (`CONTACT_DIST_MM` in `vessel_features.py` and `vessel_contact_angle.py`). Tumor and vessel masks are mutually exclusive labels, so proximity rather than voxel overlap defines contact.
   - Centerline-orthogonal circumferential contact angle (`0°`, `≤180°`, `>180°`; `vessel_contact_angle.py`), luminal stenosis (`stenosis_features.py`), and hepatic arterial variants (`arterial_variant_features.py`).
   - Straightened/stretched **curved planar reformation (CPR)** vessel views auto-navigated to the tumor-contact level (`vessel_cpr.py`, with standalone I/O helpers in `viewer_io.py`).
4. **Rule-Filtered Extrapancreatic Screening (`extra_pancreatic_predictor.py`, `pancast/tools/`):** Multi-slice screening with a local Qwen2.5-VL-7B + LoRA model under deterministic filtering, separating indeterminate/MRI-recommendation prompts from explicit suspected-metastasis phrasing.
5. **Two-Step Verification & Structured Reporting:**
   - *Pre-drafting* (`pancast/report/build_structured_report.py`): cases with a missing or empty tumor mask are routed to `review_required` instead of being reported as negative; feature modules emit explicit "not evaluated" statements when a required phase is missing.
   - *Post-drafting* (`pancast/qc/run_qc.py`): rule-based checkers cross-check the narrative Findings/Impression against the quantitative structured record (vessels, PV/SMV confluence consistency, arterial variants, ducts, extrapancreatic findings, lesion, description–impression consistency), plus an upstream reliability checker (image quality, contrast phase, segmentation source attribution).
   - Drafting (`pancast/diagnosis/`, `pancast/rag/`, `pancast/report/`) uses template retrieval plus schema-constrained narrative generation by an on-premises LLM.

## Installation

Tested with Python 3.10 on Linux with CUDA 12.6.

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126   # match your CUDA version
pip install -r requirements.txt
cp configs/config.env.example configs/config.env
# Edit configs/config.env: local model weights, on-premises LLM endpoint, data directories
set -a && source configs/config.env && set +a
```

## Usage

Modules use flat imports relative to the `pancast/` source folder, so run the scripts from inside it:

```bash
cd pancast

# 1) End-to-end: DICOM -> A/V NIfTI -> segmentation -> 3D features -> structured + text report
python run_dicom_seg_report.py \
  --case-root ../data/DICOM/EXAMPLE_CASE_001 \
  --base-dir ../data/derivatives \
  --output-root ../data/derivatives/reports

#    If arterial/venous NIfTI volumes (Image_A / Image_V) already exist, skip DICOM series selection:
#    python run_dicom_seg_report.py --skip-dicom-preprocess --patient-id EXAMPLE_CASE_001 [same paths]

# 2) Post-drafting verification (QC) of generated reports (expects structured/ and text/ subfolders)
python qc/run_qc.py --output_dir ../data/derivatives/reports --qc_dir ../data/derivatives/qc
```

### Verification outputs and alert tiers

`qc/run_qc.py` writes `qc_results.jsonl` and `qc_summary.csv`. Each flag carries a severity (`minor` / `major` / `critical`), an evidence level, and a suspected error source. The mutually exclusive alert tiers reported in the manuscript are defined by each case's highest flag severity (`overall_severity`):

| `overall_severity` | Alert tier |
|---|---|
| `critical` | Tier 1 — mandatory review alert, resolved before sign-off |
| `major` | Tier 2 — inline highlight next to the editable structured fields |
| `minor` / `pass` | Tier 3 — passive advisory / clean pass |

The `qc_status` and `recommended_action` fields are internal routing labels: `review_required` / `manual_review` is assigned to both `major` and `critical` findings (clinician attention at the field level) and should not be read as the Tier 1 rate.

The verification-module ablations can be run with the same script: `--skip_upstream` (clinical rules only), `--upstream_only` (quality/upstream checks only), and the default (both). `--enable_llm` adds an optional LLM semantic check that is off by default.

## Implementation Notes

- **Series selection:** arterial and venous series are scored with deterministic DICOM-header rules (`rule_score` in `dicom_llm_preprocess.py`), with an optional consensus vote among on-premises LLMs over series-level header metadata (models set with `--models`). This step can be bypassed with `--skip-dicom-preprocess` when phase-specific NIfTI volumes are already available.
- **Extrapancreatic wording:** positive flags from the rule-filtered screening agent are phrased into the report's extrapancreatic section by the same on-premises drafting LLM (`diagnosis/extra_pancreatic_kimi_refiner.py`). The prompt restricts the model to restating flags already emitted by the screening agent without adding findings; if the LLM is unavailable or returns invalid output, the flags are joined deterministically. The post-drafting QC then re-checks this section against the structured record.
- **LLM endpoints:** all LLM calls go to an OpenAI-compatible endpoint that you host (`LLM_BASE_URL`); no external cloud service is required.
- **Language:** generated reports and many code comments are in Chinese, matching the clinical reporting setting.

## Model Weights and Data Availability

Model weights are **not distributed** in this repository. The nnU-Net v2 tumor/vessel models and the Qwen2.5-VL-7B LoRA adapter were trained on institutional patient data; they may be made available for non-commercial research by the corresponding authors, subject to institutional approval and a data-use agreement. TotalSegmentator and Qwen2.5-VL-7B-Instruct base weights are available from their original providers under their own licenses.

Patient DICOM volumes, hospital clinical reports, and the institutional exemplar case bank are excluded to comply with IRB approvals and patient privacy regulations. A synthetic schema placeholder is provided at `pancast/rag/historical_cases_example.json`.

## Governance Checksums

The four frozen 3D vascular geometry and clinical rule modules can be verified against [`CHECKSUMS.sha256`](CHECKSUMS.sha256):

```bash
sha256sum -c CHECKSUMS.sha256
```

## License & Citation

This codebase is provided exclusively for **non-commercial academic research, reproducibility benchmarking, and peer review** under [`LICENSE`](LICENSE) (`PolyForm-Noncommercial-1.0.0`). For commercial licensing inquiries, please contact the corresponding authors at IMIT-PMCL / Ruijin Hospital, Shanghai Jiao Tong University School of Medicine.
