from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


# Bounded default so a submit script that forgets REPORT_SEG_MAX_PARALLEL cannot launch all 6 heavy
# nnUNet/TotalSegmentator processes at once (the OOM/silent-collapse failure mode). Overridable up via
# REPORT_SEG_MAX_PARALLEL when paired with enough --mem.
DEFAULT_SEG_MAX_PARALLEL = int(os.environ.get("REPORT_SEG_MAX_PARALLEL_DEFAULT", "3") or "3")

# Groups whose output can silently collapse to all-background under memory pressure (exit code 0 but
# empty masks). After the parallel waves we detect these and retry them ONE AT A TIME (no contention).
# Confluence / LHA-RHA are excluded: they are chronically empty for model reasons, so retrying wastes
# GPU time — they are only flagged. Each entry: files to delete before retry, and the vessel outputs
# whose emptiness means the group collapsed.
_RETRYABLE_GROUP_OUTPUTS = {
    "arterial_multi": {
        "purge": ["_arterial_multiclass.nii.gz", "CA.nii.gz", "CHA.nii.gz", "SA.nii.gz", "SMA.nii.gz", "tumA.nii.gz"],
        "vessels": ["CA.nii.gz", "CHA.nii.gz", "SA.nii.gz", "SMA.nii.gz"],
    },
    "venous_multi": {
        "purge": ["_venous_multiclass.nii.gz", "PV.nii.gz", "SMV.nii.gz", "SV.nii.gz"],
        "vessels": ["PV.nii.gz", "SMV.nii.gz", "SV.nii.gz"],
    },
    "tumor_v": {
        "purge": ["_tumor_v_pred.nii.gz", "tumV.nii.gz"],
        "vessels": ["tumV.nii.gz"],
    },
}


def _file_has_foreground(path: Path) -> bool:
    """True if the NIfTI mask has any non-zero voxel. Missing file -> False."""
    if not path.exists():
        return False
    try:
        import numpy as np
        import nibabel as nib
        return bool(np.any(np.asarray(nib.load(str(path)).dataobj) > 0))
    except Exception as exc:  # pragma: no cover
        print(f"[seg-qc] could not read {path}: {exc}", flush=True)
        return False


def _group_collapsed(group: str, mask_root: Path, patient_id: str) -> bool:
    spec = _RETRYABLE_GROUP_OUTPUTS.get(group)
    if not spec:
        return False
    case_dir = mask_root / patient_id
    return not any(_file_has_foreground(case_dir / v) for v in spec["vessels"])


def _purge_group_outputs(group: str, mask_root: Path, patient_id: str) -> None:
    spec = _RETRYABLE_GROUP_OUTPUTS.get(group)
    if not spec:
        return
    case_dir = mask_root / patient_id
    for name in spec["purge"]:
        try:
            (case_dir / name).unlink()
        except FileNotFoundError:
            pass
        except Exception as exc:  # pragma: no cover
            print(f"[seg-qc] could not delete {case_dir / name}: {exc}", flush=True)


def _run_group_inprocess(group: str, patient_id: str, image_root: Path, mask_root: Path,
                         fast_totalseg: bool = False) -> None:
    if group == "totalseg":
        _run_totalseg(patient_id, image_root, mask_root, fast_totalseg)
    elif group == "arterial_multi":
        _run_arterial_multi(patient_id, image_root, mask_root)
    elif group == "venous_multi":
        _run_venous_multi(patient_id, image_root, mask_root)
    elif group == "tumor_v":
        _run_tumor_v(patient_id, image_root, mask_root)
    elif group == "confluence":
        _run_confluence(patient_id, image_root, mask_root)
    elif group == "lha_rha":
        _run_lha_rha(patient_id, image_root, mask_root)
    else:
        raise ValueError(f"unknown group: {group}")


# Masks expected downstream (per phase). Chronic-empty structures are flagged but not retried.
_QC_VESSEL_MASKS = ["CA", "CHA", "SA", "SMA", "tumA", "PV", "SMV", "SV", "tumV", "Confluence", "LHA", "RHA"]
_QC_CHRONIC = ["Confluence", "RHA"]


def _write_seg_qc(mask_root: Path, patient_id: str, groups: list[str],
                  retried: list[str], collapsed_after_retry: list[str]) -> dict:
    """Write a QC summary of vessel-mask foreground so downstream never silently trusts empty masks."""
    case_dir = mask_root / patient_id
    fg = {name: _file_has_foreground(case_dir / f"{name}.nii.gz") for name in _QC_VESSEL_MASKS}
    chronic_empty = [n for n in _QC_CHRONIC if not fg.get(n, False)]
    qc = {
        "patient_id": patient_id,
        "vessel_foreground": fg,
        "retried_groups": sorted(set(retried)),
        "collapsed_after_retry": sorted(set(collapsed_after_retry)),
        "chronic_empty": chronic_empty,
        "ok": len(collapsed_after_retry) == 0,
    }
    try:
        (case_dir / "_seg_qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # pragma: no cover
        print(f"[seg-qc] could not write _seg_qc.json: {exc}", flush=True)
    if collapsed_after_retry:
        print(f"[seg-qc] WARNING: vessel groups still empty after sequential retry: "
              f"{collapsed_after_retry} — downstream report will be unreliable for these vessels", flush=True)
    if chronic_empty:
        print(f"[seg-qc] note: chronically-empty structures (model-level, not retried): {chronic_empty}", flush=True)
    return qc


def _gpu_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return len([x for x in visible.split(",") if x.strip()])
    try:
        return int(os.environ.get("SLURM_GPUS_ON_NODE", "1"))
    except ValueError:
        return 1


def _set_gpu(gpu: int | None) -> None:
    if gpu is None:
        return
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    selected = visible[gpu] if 0 <= gpu < len(visible) else str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = selected
    print(f"[parallel-seg] CUDA_VISIBLE_DEVICES={selected}", flush=True)


def _mask_exists(mask_root: Path, patient_id: str, names: list[str]) -> bool:
    case_dir = mask_root / patient_id
    return all((case_dir / name).exists() for name in names)


def _run_totalseg(patient_id: str, image_root: Path, mask_root: Path, fast: bool) -> None:
    from totalsegmentator_runner import run_totalseg_for_case

    required = [
        "totalseg_A/pancreas.nii.gz",
        "totalseg_A/aorta.nii.gz",
        "totalseg_V/pancreas.nii.gz",
        "totalseg_V/portal_vein_and_splenic_vein.nii.gz",
    ]
    if _mask_exists(mask_root, patient_id, required):
        print("[parallel-seg] TotalSegmentator outputs exist; skip", flush=True)
        return
    run_totalseg_for_case(patient_id, str(image_root), str(mask_root), fast=fast)


def _run_arterial(patient_id: str, image_root: Path, mask_root: Path) -> None:
    from vessel_seg import (
        ARTERIAL_LABEL_MAP,
        ARTERIAL_TASK,
        DEFAULT_CHECKPOINT,
        DEFAULT_FOLD,
        DEFAULT_MODEL,
        DEFAULT_TRAINER,
        LHA_RHA_FOLDS,
        LHA_RHA_LABEL_MAP,
        LHA_RHA_TASK,
        check_lha_rha_checkpoint_files,
        check_nnunet_paths,
        run_nnunet_task,
        split_multiclass_mask,
    )

    check_nnunet_paths()
    check_lha_rha_checkpoint_files(checkpoint=DEFAULT_CHECKPOINT)
    image_a = image_root / patient_id / "Image_A.nii.gz"
    output_base = mask_root / patient_id
    output_base.mkdir(parents=True, exist_ok=True)

    if not image_a.exists():
        raise FileNotFoundError(str(image_a))

    if not _mask_exists(mask_root, patient_id, ["CA.nii.gz", "CHA.nii.gz", "SA.nii.gz", "SMA.nii.gz", "tumA.nii.gz"]):
        arterial_multi_path = output_base / "_arterial_multiclass.nii.gz"
        run_nnunet_task(
            input_image_path=str(image_a),
            task_name=ARTERIAL_TASK,
            output_prediction_path=str(arterial_multi_path),
            trainer=DEFAULT_TRAINER,
            model=DEFAULT_MODEL,
            fold=DEFAULT_FOLD,
            checkpoint=DEFAULT_CHECKPOINT,
        )
        split_multiclass_mask(str(arterial_multi_path), ARTERIAL_LABEL_MAP, str(output_base))
    else:
        print("[parallel-seg] arterial multi masks exist; skip", flush=True)

    if not _mask_exists(mask_root, patient_id, ["LHA.nii.gz", "RHA.nii.gz"]):
        lha_rha_multi_path = output_base / "_lha_rha_multiclass.nii.gz"
        run_nnunet_task(
            input_image_path=str(image_a),
            task_name=LHA_RHA_TASK,
            output_prediction_path=str(lha_rha_multi_path),
            trainer=DEFAULT_TRAINER,
            model=DEFAULT_MODEL,
            fold=LHA_RHA_FOLDS,
            checkpoint=DEFAULT_CHECKPOINT,
        )
        split_multiclass_mask(str(lha_rha_multi_path), LHA_RHA_LABEL_MAP, str(output_base))
    else:
        print("[parallel-seg] LHA/RHA masks exist; skip", flush=True)


def _run_venous(patient_id: str, image_root: Path, mask_root: Path) -> None:
    from vessel_seg import (
        CONFLUENCE_TASK,
        DEFAULT_CHECKPOINT,
        DEFAULT_FOLD,
        DEFAULT_MODEL,
        DEFAULT_TRAINER,
        TUMOR_V_TASK,
        VENOUS_MULTI_LABEL_MAP,
        VENOUS_MULTI_TASK,
        check_nnunet_paths,
        run_nnunet_task,
        save_single_class_mask,
        split_multiclass_mask,
    )

    check_nnunet_paths()
    image_v = image_root / patient_id / "Image_V.nii.gz"
    output_base = mask_root / patient_id
    output_base.mkdir(parents=True, exist_ok=True)

    if not image_v.exists():
        raise FileNotFoundError(str(image_v))

    if not _mask_exists(mask_root, patient_id, ["Confluence.nii.gz"]):
        confluence_pred_path = output_base / "_confluence_pred.nii.gz"
        run_nnunet_task(
            input_image_path=str(image_v),
            task_name=CONFLUENCE_TASK,
            output_prediction_path=str(confluence_pred_path),
            trainer=DEFAULT_TRAINER,
            model=DEFAULT_MODEL,
            fold=DEFAULT_FOLD,
            checkpoint=DEFAULT_CHECKPOINT,
        )
        save_single_class_mask(str(confluence_pred_path), str(output_base / "Confluence.nii.gz"), positive_label=1)
    else:
        print("[parallel-seg] Confluence mask exists; skip", flush=True)

    if not _mask_exists(mask_root, patient_id, ["PV.nii.gz", "SMV.nii.gz", "SV.nii.gz"]):
        venous_multi_path = output_base / "_venous_multiclass.nii.gz"
        run_nnunet_task(
            input_image_path=str(image_v),
            task_name=VENOUS_MULTI_TASK,
            output_prediction_path=str(venous_multi_path),
            trainer=DEFAULT_TRAINER,
            model=DEFAULT_MODEL,
            fold=DEFAULT_FOLD,
            checkpoint=DEFAULT_CHECKPOINT,
        )
        split_multiclass_mask(str(venous_multi_path), VENOUS_MULTI_LABEL_MAP, str(output_base))
    else:
        print("[parallel-seg] venous multi masks exist; skip", flush=True)

    if not _mask_exists(mask_root, patient_id, ["tumV.nii.gz"]):
        tumor_v_pred_path = output_base / "_tumor_v_pred.nii.gz"
        run_nnunet_task(
            input_image_path=str(image_v),
            task_name=TUMOR_V_TASK,
            output_prediction_path=str(tumor_v_pred_path),
            trainer=DEFAULT_TRAINER,
            model=DEFAULT_MODEL,
            fold=DEFAULT_FOLD,
            checkpoint=DEFAULT_CHECKPOINT,
        )
        save_single_class_mask(str(tumor_v_pred_path), str(output_base / "tumV.nii.gz"), positive_label=1)
    else:
        print("[parallel-seg] venous tumor mask exists; skip", flush=True)


def _run_arterial_multi(patient_id: str, image_root: Path, mask_root: Path) -> None:
    from vessel_seg import (
        ARTERIAL_LABEL_MAP,
        ARTERIAL_TASK,
        DEFAULT_CHECKPOINT,
        DEFAULT_FOLD,
        DEFAULT_MODEL,
        DEFAULT_TRAINER,
        check_nnunet_paths,
        run_nnunet_task,
        split_multiclass_mask,
    )

    check_nnunet_paths()
    image_a = image_root / patient_id / "Image_A.nii.gz"
    output_base = mask_root / patient_id
    output_base.mkdir(parents=True, exist_ok=True)
    if not image_a.exists():
        raise FileNotFoundError(str(image_a))
    if _mask_exists(mask_root, patient_id, ["CA.nii.gz", "CHA.nii.gz", "SA.nii.gz", "SMA.nii.gz", "tumA.nii.gz"]):
        print("[parallel-seg] arterial multi masks exist; skip", flush=True)
        return
    arterial_multi_path = output_base / "_arterial_multiclass.nii.gz"
    run_nnunet_task(
        input_image_path=str(image_a),
        task_name=ARTERIAL_TASK,
        output_prediction_path=str(arterial_multi_path),
        trainer=DEFAULT_TRAINER,
        model=DEFAULT_MODEL,
        fold=DEFAULT_FOLD,
        checkpoint=DEFAULT_CHECKPOINT,
    )
    split_multiclass_mask(str(arterial_multi_path), ARTERIAL_LABEL_MAP, str(output_base))


def _run_lha_rha(patient_id: str, image_root: Path, mask_root: Path) -> None:
    from vessel_seg import (
        DEFAULT_CHECKPOINT,
        DEFAULT_MODEL,
        DEFAULT_TRAINER,
        LHA_RHA_FOLDS,
        LHA_RHA_LABEL_MAP,
        LHA_RHA_TASK,
        check_lha_rha_checkpoint_files,
        check_nnunet_paths,
        run_nnunet_task,
        split_multiclass_mask,
    )

    check_nnunet_paths()
    check_lha_rha_checkpoint_files(checkpoint=DEFAULT_CHECKPOINT)
    image_a = image_root / patient_id / "Image_A.nii.gz"
    output_base = mask_root / patient_id
    output_base.mkdir(parents=True, exist_ok=True)
    if not image_a.exists():
        raise FileNotFoundError(str(image_a))
    if _mask_exists(mask_root, patient_id, ["LHA.nii.gz", "RHA.nii.gz"]):
        print("[parallel-seg] LHA/RHA masks exist; skip", flush=True)
        return
    lha_rha_multi_path = output_base / "_lha_rha_multiclass.nii.gz"
    run_nnunet_task(
        input_image_path=str(image_a),
        task_name=LHA_RHA_TASK,
        output_prediction_path=str(lha_rha_multi_path),
        trainer=DEFAULT_TRAINER,
        model=DEFAULT_MODEL,
        fold=LHA_RHA_FOLDS,
        checkpoint=DEFAULT_CHECKPOINT,
    )
    split_multiclass_mask(str(lha_rha_multi_path), LHA_RHA_LABEL_MAP, str(output_base))


def _run_confluence(patient_id: str, image_root: Path, mask_root: Path) -> None:
    from vessel_seg import (
        CONFLUENCE_TASK,
        DEFAULT_CHECKPOINT,
        DEFAULT_FOLD,
        DEFAULT_MODEL,
        DEFAULT_TRAINER,
        check_nnunet_paths,
        run_nnunet_task,
        save_single_class_mask,
    )

    check_nnunet_paths()
    image_v = image_root / patient_id / "Image_V.nii.gz"
    output_base = mask_root / patient_id
    output_base.mkdir(parents=True, exist_ok=True)
    if not image_v.exists():
        raise FileNotFoundError(str(image_v))
    if _mask_exists(mask_root, patient_id, ["Confluence.nii.gz"]):
        print("[parallel-seg] Confluence mask exists; skip", flush=True)
        return
    confluence_pred_path = output_base / "_confluence_pred.nii.gz"
    run_nnunet_task(
        input_image_path=str(image_v),
        task_name=CONFLUENCE_TASK,
        output_prediction_path=str(confluence_pred_path),
        trainer=DEFAULT_TRAINER,
        model=DEFAULT_MODEL,
        fold=DEFAULT_FOLD,
        checkpoint=DEFAULT_CHECKPOINT,
    )
    save_single_class_mask(str(confluence_pred_path), str(output_base / "Confluence.nii.gz"), positive_label=1)


def _run_venous_multi(patient_id: str, image_root: Path, mask_root: Path) -> None:
    from vessel_seg import (
        DEFAULT_CHECKPOINT,
        DEFAULT_FOLD,
        DEFAULT_MODEL,
        DEFAULT_TRAINER,
        VENOUS_MULTI_LABEL_MAP,
        VENOUS_MULTI_TASK,
        check_nnunet_paths,
        run_nnunet_task,
        split_multiclass_mask,
    )

    check_nnunet_paths()
    image_v = image_root / patient_id / "Image_V.nii.gz"
    output_base = mask_root / patient_id
    output_base.mkdir(parents=True, exist_ok=True)
    if not image_v.exists():
        raise FileNotFoundError(str(image_v))
    if _mask_exists(mask_root, patient_id, ["PV.nii.gz", "SMV.nii.gz", "SV.nii.gz"]):
        print("[parallel-seg] venous multi masks exist; skip", flush=True)
        return
    venous_multi_path = output_base / "_venous_multiclass.nii.gz"
    run_nnunet_task(
        input_image_path=str(image_v),
        task_name=VENOUS_MULTI_TASK,
        output_prediction_path=str(venous_multi_path),
        trainer=DEFAULT_TRAINER,
        model=DEFAULT_MODEL,
        fold=DEFAULT_FOLD,
        checkpoint=DEFAULT_CHECKPOINT,
    )
    split_multiclass_mask(str(venous_multi_path), VENOUS_MULTI_LABEL_MAP, str(output_base))


def _run_tumor_v(patient_id: str, image_root: Path, mask_root: Path) -> None:
    from vessel_seg import (
        DEFAULT_CHECKPOINT,
        DEFAULT_FOLD,
        DEFAULT_MODEL,
        DEFAULT_TRAINER,
        TUMOR_V_TASK,
        check_nnunet_paths,
        run_nnunet_task,
        save_single_class_mask,
    )

    check_nnunet_paths()
    image_v = image_root / patient_id / "Image_V.nii.gz"
    output_base = mask_root / patient_id
    output_base.mkdir(parents=True, exist_ok=True)
    if not image_v.exists():
        raise FileNotFoundError(str(image_v))
    if _mask_exists(mask_root, patient_id, ["tumV.nii.gz"]):
        print("[parallel-seg] venous tumor mask exists; skip", flush=True)
        return
    tumor_v_pred_path = output_base / "_tumor_v_pred.nii.gz"
    run_nnunet_task(
        input_image_path=str(image_v),
        task_name=TUMOR_V_TASK,
        output_prediction_path=str(tumor_v_pred_path),
        trainer=DEFAULT_TRAINER,
        model=DEFAULT_MODEL,
        fold=DEFAULT_FOLD,
        checkpoint=DEFAULT_CHECKPOINT,
    )
    save_single_class_mask(str(tumor_v_pred_path), str(output_base / "tumV.nii.gz"), positive_label=1)


# Stale-mask guard (prod fix 2026-10-21). Every run re-converts DICOM -> Image_A/V (the A/V series
# choice is LLM-voted and can flip between runs), but every segmentation group skips when its mask
# files exist. A retry therefore paired NEW images with the PREVIOUS run's masks: on cases whose A/V
# series have different slice counts this crashed in feature extraction (broadcast (629,512,512) vs
# (252,512,512)); on same-grid cases it silently swapped A/V masks. Fix: fingerprint the input images
# (geometry + voxel hash) next to the masks; if they differ from what the masks were made from (or no
# fingerprint exists while masks do), purge all segmentation outputs so every group re-runs.
_INPUTS_FINGERPRINT = "_seg_inputs.json"


def _image_fingerprint(path: Path) -> dict | None:
    if not path.exists():
        return None
    import hashlib
    import SimpleITK as sitk

    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayViewFromImage(img)
    return {
        "size": list(img.GetSize()),
        "spacing": [round(float(v), 4) for v in img.GetSpacing()],
        "origin": [round(float(v), 3) for v in img.GetOrigin()],
        "direction": [round(float(v), 4) for v in img.GetDirection()],
        "voxel_sha1": hashlib.sha1(arr.tobytes()).hexdigest(),
    }


def _seg_outputs(case_dir: Path) -> list[Path]:
    if not case_dir.is_dir():
        return []
    outs = [p for p in case_dir.iterdir() if p.is_file() and p.name.endswith(".nii.gz")]
    outs += [p for p in (case_dir / "_seg_qc.json",) if p.exists()]
    outs += [p for p in (case_dir / "totalseg_A", case_dir / "totalseg_V") if p.is_dir()]
    return outs


def _guard_stale_masks(patient_id: str, image_root: Path, mask_root: Path, full_run: bool) -> None:
    import shutil

    case_dir = mask_root / patient_id
    current = {ph: _image_fingerprint(image_root / patient_id / f"Image_{ph}.nii.gz") for ph in ("A", "V")}
    fp_path = case_dir / _INPUTS_FINGERPRINT
    previous = None
    if fp_path.exists():
        try:
            previous = json.loads(fp_path.read_text(encoding="utf-8"))
        except Exception:
            previous = None
    outputs = _seg_outputs(case_dir)
    if not full_run:
        # A partial run (--skip-totalseg / --skip-nnunet) cannot regenerate what a purge would delete.
        if outputs and previous is not None and previous != current:
            raise RuntimeError("[seg-guard] input images changed since masks were made; a partial "
                               "segmentation run would mix stale and new masks. Re-run full segmentation.")
        if outputs and previous is None:
            print("[seg-guard] WARNING: no input fingerprint for existing masks (partial run; not purged)", flush=True)
        return
    if outputs and previous != current:
        why = "no input fingerprint" if previous is None else "input images changed since masks were made"
        print(f"[seg-guard] {why} -> purging {len(outputs)} stale segmentation outputs", flush=True)
        for p in outputs:
            try:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
            except Exception as exc:  # pragma: no cover
                print(f"[seg-guard] could not delete {p}: {exc}", flush=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    fp_path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def run_parallel_segmentation_for_case(
    patient_id: str,
    image_root: str | Path,
    mask_root: str | Path,
    *,
    run_totalseg: bool = True,
    run_nnunet: bool = True,
    fast_totalseg: bool = False,
    gpu_count: int | None = None,
) -> None:
    image_root = Path(image_root)
    mask_root = Path(mask_root)
    gpu_count = gpu_count or _gpu_count()

    groups: list[str] = []
    if run_totalseg:
        groups.append("totalseg")
    if run_nnunet:
        groups.extend(["tumor_v", "confluence", "venous_multi", "arterial_multi", "lha_rha"])

    if not groups:
        print("[parallel-seg] nothing to run", flush=True)
        return

    _guard_stale_masks(patient_id, image_root, mask_root, full_run=run_totalseg and run_nnunet)

    if gpu_count < len(groups) and len(groups) > 1:
        print(f"[parallel-seg] only {gpu_count} GPU visible for {len(groups)} groups; falling back to sequential segmentation", flush=True)
        if run_totalseg:
            _run_totalseg(patient_id, image_root, mask_root, fast_totalseg)
        if run_nnunet:
            from vessel_seg import run_nnunet_for_case

            run_nnunet_for_case(patient_id, image_root=str(image_root), mask_root=str(mask_root))
        return

    # Cap how many segmentation groups run at once. Each group is a full nnUNet/TotalSegmentator
    # process that loads the (possibly very large) volume + model into CPU RAM; launching all 6 at
    # once is what OOM-killed / silently collapsed the large-volume cases (e.g. patient 601860250 ->
    # empty venous; 611975648 submitted uncapped -> empty arterial). Default is now BOUNDED to
    # DEFAULT_SEG_MAX_PARALLEL so a submit script that forgets REPORT_SEG_MAX_PARALLEL can't regress
    # to the all-at-once config. REPORT_SEG_MAX_PARALLEL still overrides (raise it only with matching
    # --mem). Never exceeds gpu_count.
    max_parallel = min(gpu_count, DEFAULT_SEG_MAX_PARALLEL)
    try:
        env_cap = int(os.environ.get("REPORT_SEG_MAX_PARALLEL", "0"))
        if env_cap > 0:
            max_parallel = env_cap
    except Exception:
        pass
    max_parallel = max(1, min(max_parallel, gpu_count))

    script = Path(__file__).resolve()
    indexed_groups = list(enumerate(groups))
    failed: list[str] = []
    for wave_start in range(0, len(indexed_groups), max_parallel):
        wave = indexed_groups[wave_start:wave_start + max_parallel]
        procs: list[tuple[str, subprocess.Popen[bytes]]] = []
        for idx, group in wave:
            gpu = idx % gpu_count
            cmd = [
                sys.executable,
                str(script),
                "--worker",
                group,
                "--patient-id",
                patient_id,
                "--image-root",
                str(image_root),
                "--mask-root",
                str(mask_root),
                "--gpu",
                str(gpu),
            ]
            if fast_totalseg:
                cmd.append("--fast-totalseg")
            print(f"[parallel-seg] launch {group} on GPU {gpu} (wave {wave_start // max_parallel + 1}, max_parallel={max_parallel})", flush=True)
            procs.append((group, subprocess.Popen(cmd)))

        for group, proc in procs:
            code = proc.wait()
            print(f"[parallel-seg] {group} exit={code}", flush=True)
            if code != 0:
                failed.append(group)

    # --- QC gate: repair silently-collapsed groups (exit 0 but empty masks) or hard failures -------
    retry_groups = [
        group for group in groups
        if group in _RETRYABLE_GROUP_OUTPUTS
        and (group in failed or _group_collapsed(group, mask_root, patient_id))
    ]
    retried: list[str] = []
    still_empty: list[str] = []
    for group in retry_groups:
        print(f"[seg-qc] {group} collapsed/failed after parallel run -> purge + sequential retry", flush=True)
        _purge_group_outputs(group, mask_root, patient_id)
        try:
            _run_group_inprocess(group, patient_id, image_root, mask_root, fast_totalseg)
            retried.append(group)
            if group in failed:
                failed.remove(group)
        except Exception as exc:
            print(f"[seg-qc] sequential retry of {group} raised: {exc}", flush=True)
        if _group_collapsed(group, mask_root, patient_id):
            still_empty.append(group)

    _write_seg_qc(mask_root, patient_id, groups, retried, still_empty)

    if failed:
        raise RuntimeError("parallel segmentation failed: " + ", ".join(sorted(set(failed))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent segmentation groups on separate GPUs.")
    parser.add_argument(
        "--worker",
        choices=["totalseg", "arterial", "venous", "tumor_v", "confluence", "venous_multi", "arterial_multi", "lha_rha"],
        required=True,
    )
    parser.add_argument("--patient-id", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--mask-root", required=True)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--fast-totalseg", action="store_true")
    args = parser.parse_args()

    _set_gpu(args.gpu)
    image_root = Path(args.image_root)
    mask_root = Path(args.mask_root)

    if args.worker == "totalseg":
        _run_totalseg(args.patient_id, image_root, mask_root, args.fast_totalseg)
    elif args.worker == "arterial":
        _run_arterial(args.patient_id, image_root, mask_root)
    elif args.worker == "venous":
        _run_venous(args.patient_id, image_root, mask_root)
    elif args.worker == "tumor_v":
        _run_tumor_v(args.patient_id, image_root, mask_root)
    elif args.worker == "confluence":
        _run_confluence(args.patient_id, image_root, mask_root)
    elif args.worker == "venous_multi":
        _run_venous_multi(args.patient_id, image_root, mask_root)
    elif args.worker == "arterial_multi":
        _run_arterial_multi(args.patient_id, image_root, mask_root)
    elif args.worker == "lha_rha":
        _run_lha_rha(args.patient_id, image_root, mask_root)


if __name__ == "__main__":
    main()
