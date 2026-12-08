# PANCAST: Clinician-Supervised Multi-Agent Workflow for Preoperative Pancreatic CT Staging

**PANCAST** (*PANcreatic CAncer Structured Triage*) is a clinician-supervised multi-agent computational workflow for standardized preoperative CT vascular staging, curved planar vessel visualization, and structured reporting in pancreatic ductal adenocarcinoma (PDAC).

> **Academic & Non-Commercial Research Use Only.** Licensed under the **PolyForm Noncommercial License 1.0.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for clinical safety boundaries and excluded institutional data.

## Core Architecture

1. **Image-Quality Verification (`dicom_preprocess.py`, `dicom_llm_preprocess.py`):** Verifies canonical orientation and mandatory arterial and portal venous contrast phases.
2. **3D Anatomical Segmentation (`totalsegmentator_runner.py`, `vessel_seg.py`):** Combines TotalSegmentator organ/vessel priors with dual-phase nnU-Net v2 tumor and eight-vessel masks.
3. **Quantitative 3D Vascular Geometry & Visualization (`pancast/features/`, `pancast/rules/`, `pancast/visualization/vessel_cpr.py`):**
   - Applies a physical **2.0-mm outer-surface tumor–vessel distance threshold** (`vessel_features.py`) across thin perivascular retroperitoneal fat planes.
   - Measures centerline-orthogonal circumferential contact angles (`0°`, `<=180°`, `>180°`; `vessel_contact_angle.py`), luminal stenosis (`stenosis_features.py`), and hepatic arterial variants (`arterial_variant_features.py`).
   - Generates stretched longitudinal **curved planar reformation (CPR)** vessel views (`vessel_cpr.py`) for direct radiologist and surgical inspection.
4. **Rule-Verified Extrapancreatic Screening (`extra_pancreatic_predictor.py`, `pancast/tools/`):** Multi-slice visual screening under deterministic rule filtering, separating indeterminate MRI-recommendation prompts from high-specificity metastasis phrasing.
5. **Two-Step Verification & Structured Reporting (`pancast/diagnosis/`, `pancast/report/`, `pancast/pipeline/`):** Routes cases into *reportable*, *review required*, or *non-evaluable* (tier-1 mandatory alerts, tier-2 inline highlights, tier-3 passive advisories) and cross-checks narrative text against quantitative 3D tables.

## Governance Checksums

The four frozen 3D vascular geometry and clinical rule modules evaluated across all retrospective, external multi-center, and prospective cohorts can be verified against [`CHECKSUMS.sha256`](CHECKSUMS.sha256):

```bash
sha256sum -c CHECKSUMS.sha256
```

## Configuration & Usage

```bash
pip install -r requirements.txt
cp configs/config.env.example configs/config.env
# Edit configs/config.env to point to local model weights, on-premises LLM endpoint, and cohort directories
set -a && source configs/config.env && set +a

# End-to-end DICOM -> Segmentation -> Structured Report
python -m pancast.run_dicom_seg_report \
  --case-root ./data/DICOM/EXAMPLE_CASE_001 \
  --base-dir ./data/derivatives \
  --output-root ./data/derivatives/reports
```

## Privacy & Data Exclusion

To comply with institutional IRB approvals and patient privacy regulations, patient DICOM volumes, hospital clinical reports, authentication credentials, and the institutional exemplar case bank are excluded from this repository. A synthetic schema placeholder is provided at `pancast/rag/historical_cases_example.json`.

## License & Citation

This codebase is provided exclusively for **non-commercial academic research, reproducibility benchmarking, and peer review** under [`LICENSE`](LICENSE) (`PolyForm-Noncommercial-1.0.0`). For commercial licensing inquiries, please contact the corresponding authors at IMIT-PMCL / Ruijin Hospital, Shanghai Jiao Tong University School of Medicine.
