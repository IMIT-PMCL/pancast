import os
import sys
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np


NNUNET_ROOT = os.environ.get("REPORT_NNUNET_ROOT", r"./data\nnUNet")
NNUNET_RAW_DATA_BASE = os.environ.get("NNUNET_RAW_DATA_BASE", os.path.join(NNUNET_ROOT, "nnUNet_raw"))
NNUNET_PREPROCESSED = os.environ.get("NNUNET_PREPROCESSED", os.path.join(NNUNET_ROOT, "nnUNet_preprocessed"))
NNUNET_RESULTS_FOLDER = os.environ.get("RESULTS_FOLDER", os.path.join(NNUNET_ROOT, "nnUNet_trained_models"))

ARTERIAL_TASK = "Task011_ArterialMulti"
CONFLUENCE_TASK = "Task006_Confluence"
VENOUS_MULTI_TASK = "Task012_VenousMulti"
TUMOR_V_TASK = "Task013_tumorV"
LHA_RHA_TASK = "Task014_LHA_RHA"

_MODEL_3D_ROOT = os.path.join(NNUNET_RESULTS_FOLDER, "nnUNet", "3d_fullres")
ARTERIAL_MODEL_DIR = os.path.join(_MODEL_3D_ROOT, "Task011_ArterialMulti", "nnUNetTrainerV2__nnUNetPlansv2.1", "fold_0")
CONFLUENCE_MODEL_DIR = os.path.join(_MODEL_3D_ROOT, "Task006_Confluence", "nnUNetTrainerV2__nnUNetPlansv2.1", "fold_0")
VENOUS_MULTI_MODEL_DIR = os.path.join(_MODEL_3D_ROOT, "Task012_VenousMulti", "nnUNetTrainerV2__nnUNetPlansv2.1", "fold_0")
TUMOR_V_MODEL_DIR = os.path.join(_MODEL_3D_ROOT, "Task013_tumorV", "nnUNetTrainerV2__nnUNetPlansv2.1", "fold_0")
LHA_RHA_MODEL_DIR = os.path.join(_MODEL_3D_ROOT, "Task014_LHA_RHA", "nnUNetTrainerV2__nnUNetPlansv2.1")

ARTERIAL_LABEL_MAP = {
    1: "CA",
    2: "CHA",
    3: "SA",
    4: "SMA",
    5: "tumA",
}

# Task012_VenousMulti 的标签映射来自 dataset.json：
# 1 Confluence, 2 PV, 3 SMV, 4 SV, 5 tumV
# 这里按你的要求，只取 PV / SMV / SV
VENOUS_MULTI_LABEL_MAP = {
    2: "PV",
    3: "SMV",
    4: "SV",
}

# Task014_LHA_RHA：动脉期输入，输出肝左动脉 / 肝右动脉
# 如果你的 dataset.json 里标签顺序不是 1=LHA, 2=RHA，只需要改这里。
LHA_RHA_LABEL_MAP = {
    1: "LHA",
    2: "RHA",
}

DEFAULT_TRAINER = "nnUNetTrainerV2"
DEFAULT_MODEL = "3d_fullres"
DEFAULT_FOLD = "0"
DEFAULT_CHECKPOINT = "model_best"

# LHA/RHA 已经完成 5 折训练，推理时建议默认使用 5 折 ensemble。
LHA_RHA_FOLDS = ["0", "1", "2", "3", "4"]


def build_nnunet_env():
    env = os.environ.copy()
    env["nnUNet_raw_data_base"] = NNUNET_RAW_DATA_BASE
    env["nnUNet_preprocessed"] = NNUNET_PREPROCESSED
    env["RESULTS_FOLDER"] = NNUNET_RESULTS_FOLDER
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    return env


def check_nnunet_paths():
    path_dict = {
        "nnUNet_raw_data_base": NNUNET_RAW_DATA_BASE,
        "nnUNet_preprocessed": NNUNET_PREPROCESSED,
        "RESULTS_FOLDER": NNUNET_RESULTS_FOLDER,
        "ARTERIAL_MODEL_DIR": ARTERIAL_MODEL_DIR,
        "CONFLUENCE_MODEL_DIR": CONFLUENCE_MODEL_DIR,
        "VENOUS_MULTI_MODEL_DIR": VENOUS_MULTI_MODEL_DIR,
        "TUMOR_V_MODEL_DIR": TUMOR_V_MODEL_DIR,
        "LHA_RHA_MODEL_DIR": LHA_RHA_MODEL_DIR,
    }
    for key, path in path_dict.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"{key} 路径不存在: {path}")

    for fold in LHA_RHA_FOLDS:
        fold_dir = os.path.join(LHA_RHA_MODEL_DIR, f"fold_{fold}")
        if not os.path.exists(fold_dir):
            raise FileNotFoundError(f"LHA/RHA 第 {fold} 折模型路径不存在: {fold_dir}")


def check_lha_rha_checkpoint_files(checkpoint: str = DEFAULT_CHECKPOINT):
    """
    检查 LHA/RHA 五折模型的 checkpoint 文件是否齐全。
    默认检查 model_best.model / model_best.model.pkl。
    如果你只有 model_final_checkpoint，需要把 DEFAULT_CHECKPOINT 改成 model_final_checkpoint，
    或者调用 run_nnunet_for_case(..., checkpoint="model_final_checkpoint")。
    """
    missing = []
    for fold in LHA_RHA_FOLDS:
        fold_dir = os.path.join(LHA_RHA_MODEL_DIR, f"fold_{fold}")
        for suffix in [".model", ".model.pkl"]:
            f = os.path.join(fold_dir, checkpoint + suffix)
            if not os.path.exists(f):
                missing.append(f)

    if missing:
        msg = "LHA/RHA 五折模型 checkpoint 文件不齐全：\n" + "\n".join(missing)
        msg += "\n\n如果这些文件不存在，但每个 fold 里有 model_final_checkpoint.model / .pkl，请把 checkpoint 改成 model_final_checkpoint。"
        raise FileNotFoundError(msg)


def _trainer_root_from_model_dir(model_dir: str) -> str:
    model_dir = os.path.normpath(model_dir)
    if model_dir and os.path.basename(model_dir).lower().startswith("fold_"):
        return os.path.dirname(model_dir)
    return model_dir


def _postprocessing_ready(model_dir: str) -> bool:
    trainer_root = _trainer_root_from_model_dir(model_dir)
    if not trainer_root:
        return False
    return os.path.exists(os.path.join(trainer_root, "postprocessing.json"))


def _try_run_consolidate_folds(model_dir: str):
    trainer_root = _trainer_root_from_model_dir(model_dir)
    if not trainer_root or not os.path.exists(trainer_root):
        return
    if _postprocessing_ready(model_dir):
        return
    # Prod fix 2026-10-21: the frozen model store (models/*@2026-08-30) is read-only and ships no
    # cross-validation outputs, so consolidate_folds can never succeed there ("some folds are missing")
    # and only spams the log on every case. nnUNet_predict runs fine without postprocessing.json.
    if not os.access(trainer_root, os.W_OK):
        print(f"[nnunet] {os.path.basename(os.path.dirname(trainer_root))}: no postprocessing.json in "
              f"read-only model store; predicting without postprocessing (expected)")
        return

    env = build_nnunet_env()
    print(f"检测到缺少 postprocessing.json，尝试自动执行 consolidate_folds: {trainer_root}")

    py_snippets = [
        ("nnunet.postprocessing.consolidate_postprocessing", "consolidate_folds"),
        ("nnunet.postprocessing.consolidate_postprocessing_simple", "consolidate_folds"),
    ]
    for module_name, func_name in py_snippets:
        code = (
            "import os; "
            f"from {module_name} import {func_name}; "
            f"os.chdir(r\"{trainer_root}\"); "
            f"{func_name}(r\"{trainer_root}\")"
        )
        try:
            subprocess.run([sys.executable, "-c", code], check=True, env=env)
            if _postprocessing_ready(model_dir):
                print(f"已自动生成 postprocessing.json: {trainer_root}")
                return
        except Exception:
            continue

    cli_candidates = [
        ["nnUNet_determine_postprocessing", "-m", trainer_root],
        ["nnUNet_consolidate_folds", trainer_root],
    ]
    for cmd in cli_candidates:
        try:
            subprocess.run(cmd, check=True, env=env)
            if _postprocessing_ready(model_dir):
                print(f"已自动生成 postprocessing.json: {trainer_root}")
                return
        except Exception:
            continue

    print(f"[提示] 未能自动完成 consolidate_folds，可在该目录手动执行后处理准备: {trainer_root}")


def get_nnunet_predict_command():
    candidates = [
        ["nnUNet_predict"],
        [sys.executable, "-m", "nnunet.inference.predict_simple"],
    ]

    env = build_nnunet_env()

    for cmd in candidates:
        try:
            subprocess.run(
                cmd + ["-h"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                env=env
            )
            return cmd
        except Exception:
            continue

    raise RuntimeError(
        "未找到 nnUNet_predict 命令。\n"
        "请先在当前环境测试：\n"
        "1. nnUNet_predict -h\n"
        "或\n"
        "2. python -m nnunet.inference.predict_simple -h"
    )


NNUNET_PREDICT_CMD = get_nnunet_predict_command()


def _prepare_temp_io(output_dir: str, temp_name: str):
    temp_root = os.path.join(output_dir, "_nnunet_temp")
    os.makedirs(temp_root, exist_ok=True)

    temp_input_dir = os.path.join(temp_root, f"input_{temp_name}")
    temp_output_dir = os.path.join(temp_root, f"output_{temp_name}")

    if os.path.exists(temp_input_dir):
        shutil.rmtree(temp_input_dir)
    if os.path.exists(temp_output_dir):
        shutil.rmtree(temp_output_dir)

    os.makedirs(temp_input_dir, exist_ok=True)
    os.makedirs(temp_output_dir, exist_ok=True)
    return temp_input_dir, temp_output_dir


def _cleanup_temp_dirs(*dirs):
    for d in dirs:
        if d and os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)


def _resolve_prediction_file(temp_output_dir: str) -> str:
    pred_file = os.path.join(temp_output_dir, "case.nii.gz")
    if os.path.exists(pred_file):
        return pred_file

    nii_candidates = [
        os.path.join(temp_output_dir, f)
        for f in os.listdir(temp_output_dir)
        if f.endswith(".nii.gz")
    ]
    if len(nii_candidates) == 1:
        return nii_candidates[0]

    raise RuntimeError(f"推理完成但未找到唯一输出文件: {temp_output_dir}")


def _normalize_folds(fold):
    """
    nnU-Net v1 的 -f 参数可以接收多个 fold。
    支持："0"、"0 1 2 3 4"、["0", "1", "2", "3", "4"]、"all"。
    """
    if fold is None:
        return []

    if isinstance(fold, (list, tuple, set)):
        return [str(x) for x in fold]

    fold = str(fold).strip()
    if not fold:
        return []

    if fold.lower() == "all":
        return ["0", "1", "2", "3", "4"]

    return fold.split()


def run_nnunet_task(
    input_image_path: str,
    task_name: str,
    output_prediction_path: str,
    trainer: str = DEFAULT_TRAINER,
    model: str = DEFAULT_MODEL,
    fold: str = DEFAULT_FOLD,
    checkpoint: str = DEFAULT_CHECKPOINT,
):
    if not os.path.exists(input_image_path):
        raise FileNotFoundError(f"输入影像不存在: {input_image_path}")

    output_dir = os.path.dirname(output_prediction_path)
    os.makedirs(output_dir, exist_ok=True)

    temp_name = os.path.basename(output_prediction_path).replace(".nii.gz", "")
    temp_input_dir, temp_output_dir = _prepare_temp_io(output_dir, temp_name)

    temp_input_file = os.path.join(temp_input_dir, "case_0000.nii.gz")
    shutil.copy2(input_image_path, temp_input_file)

    model_dir_map = {
        ARTERIAL_TASK: ARTERIAL_MODEL_DIR,
        CONFLUENCE_TASK: CONFLUENCE_MODEL_DIR,
        VENOUS_MULTI_TASK: VENOUS_MULTI_MODEL_DIR,
        TUMOR_V_TASK: TUMOR_V_MODEL_DIR,
        LHA_RHA_TASK: LHA_RHA_MODEL_DIR,
    }
    _try_run_consolidate_folds(model_dir_map.get(task_name, ""))

    fold_args = _normalize_folds(fold)
    cmd = NNUNET_PREDICT_CMD + [
        "-i", temp_input_dir,
        "-o", temp_output_dir,
        "-t", task_name,
        "-tr", trainer,
        "-m", model,
    ]
    if fold_args:
        cmd += ["-f"] + fold_args
    cmd += ["-chk", checkpoint]

    env = build_nnunet_env()

    print(f"\n开始 nnU-Net 推理: {task_name}")
    print(f"输入影像: {input_image_path}")
    print(f"输出预测: {output_prediction_path}")
    print("执行命令:")
    print(" ".join(cmd))

    try:
        start_time = time.time()
        subprocess.run(cmd, check=True, env=env)
        duration = (time.time() - start_time) / 60
        print(f"{task_name} 推理完成 | 耗时: {duration:.2f} 分钟")

        pred_file = _resolve_prediction_file(temp_output_dir)
        shutil.copy2(pred_file, output_prediction_path)
        print(f"已保存预测结果: {output_prediction_path}")

    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"{task_name} 推理失败，返回码: {e.returncode}")

    finally:
        _cleanup_temp_dirs(temp_input_dir, temp_output_dir)


def split_multiclass_mask(multiclass_path: str, label_map: dict, output_dir: str):
    if not os.path.exists(multiclass_path):
        raise FileNotFoundError(f"多分类结果不存在: {multiclass_path}")

    os.makedirs(output_dir, exist_ok=True)

    nii = nib.load(multiclass_path)
    data = nii.get_fdata()
    affine = nii.affine
    header = nii.header.copy()

    unique_vals = np.unique(data)
    print(f"\n开始拆分多分类掩膜: {multiclass_path}")
    print(f"检测到标签值: {unique_vals}")

    for label_value, roi_name in label_map.items():
        binary = (data == label_value).astype(np.uint8)
        out_path = os.path.join(output_dir, f"{roi_name}.nii.gz")

        out_nii = nib.Nifti1Image(binary, affine, header)
        nib.save(out_nii, out_path)

        voxel_count = int(binary.sum())
        print(f"已生成 {roi_name}.nii.gz | label={label_value} | 前景体素数={voxel_count}")


def save_single_class_mask(pred_path: str, out_path: str, positive_label: int = 1):
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"单分类预测结果不存在: {pred_path}")

    nii = nib.load(pred_path)
    data = nii.get_fdata()
    binary = (data == positive_label).astype(np.uint8)

    out_nii = nib.Nifti1Image(binary, nii.affine, nii.header.copy())
    nib.save(out_nii, out_path)
    print(f"已生成 {out_path} | 正类标签={positive_label} | 前景体素数={int(binary.sum())}")


def run_nnunet_for_case(
    patient_id: str,
    image_root: str = r"./data\Image",
    mask_root: str = r"./data\Mask",
    trainer: str = DEFAULT_TRAINER,
    model: str = DEFAULT_MODEL,
    fold: str = DEFAULT_FOLD,
    checkpoint: str = DEFAULT_CHECKPOINT,
):
    check_nnunet_paths()
    check_lha_rha_checkpoint_files(checkpoint=checkpoint)

    image_a = os.path.join(image_root, patient_id, "Image_A.nii.gz")
    image_v = os.path.join(image_root, patient_id, "Image_V.nii.gz")
    output_base = os.path.join(mask_root, patient_id)

    if not os.path.exists(image_a):
        raise FileNotFoundError(f"动脉期影像不存在: {image_a}")
    if not os.path.exists(image_v):
        raise FileNotFoundError(f"静脉期影像不存在: {image_v}")

    os.makedirs(output_base, exist_ok=True)

    print(f"\n当前病例: {patient_id}")
    print(f"nnU-Net 输出目录: {output_base}")
    print("本次使用模型:")
    print(f"  动脉期多分类: {ARTERIAL_MODEL_DIR}")
    print(f"  汇合部单分类: {CONFLUENCE_MODEL_DIR}")
    print(f"  静脉期多分类: {VENOUS_MULTI_MODEL_DIR}")
    print(f"  肿瘤单分类: {TUMOR_V_MODEL_DIR}")
    print(f"  肝左/肝右动脉五折: {LHA_RHA_MODEL_DIR}")

    arterial_multi_path = os.path.join(output_base, "_arterial_multiclass.nii.gz")
    run_nnunet_task(
        input_image_path=image_a,
        task_name=ARTERIAL_TASK,
        output_prediction_path=arterial_multi_path,
        trainer=trainer,
        model=model,
        fold=fold,
        checkpoint=checkpoint,
    )
    split_multiclass_mask(
        multiclass_path=arterial_multi_path,
        label_map=ARTERIAL_LABEL_MAP,
        output_dir=output_base,
    )

    # 肝左动脉 / 肝右动脉：使用动脉期 Image_A，并使用 5 折 ensemble 推理。
    lha_rha_multi_path = os.path.join(output_base, "_lha_rha_multiclass.nii.gz")
    run_nnunet_task(
        input_image_path=image_a,
        task_name=LHA_RHA_TASK,
        output_prediction_path=lha_rha_multi_path,
        trainer=trainer,
        model=model,
        fold=LHA_RHA_FOLDS,
        checkpoint=checkpoint,
    )
    split_multiclass_mask(
        multiclass_path=lha_rha_multi_path,
        label_map=LHA_RHA_LABEL_MAP,
        output_dir=output_base,
    )

    confluence_pred_path = os.path.join(output_base, "_confluence_pred.nii.gz")
    run_nnunet_task(
        input_image_path=image_v,
        task_name=CONFLUENCE_TASK,
        output_prediction_path=confluence_pred_path,
        trainer=trainer,
        model=model,
        fold=fold,
        checkpoint=checkpoint,
    )
    save_single_class_mask(
        pred_path=confluence_pred_path,
        out_path=os.path.join(output_base, "Confluence.nii.gz"),
        positive_label=1,
    )

    venous_multi_path = os.path.join(output_base, "_venous_multiclass.nii.gz")
    run_nnunet_task(
        input_image_path=image_v,
        task_name=VENOUS_MULTI_TASK,
        output_prediction_path=venous_multi_path,
        trainer=trainer,
        model=model,
        fold=fold,
        checkpoint=checkpoint,
    )
    split_multiclass_mask(
        multiclass_path=venous_multi_path,
        label_map=VENOUS_MULTI_LABEL_MAP,
        output_dir=output_base,
    )

    tumor_v_pred_path = os.path.join(output_base, "_tumor_v_pred.nii.gz")
    run_nnunet_task(
        input_image_path=image_v,
        task_name=TUMOR_V_TASK,
        output_prediction_path=tumor_v_pred_path,
        trainer=trainer,
        model=model,
        fold=fold,
        checkpoint=checkpoint,
    )
    save_single_class_mask(
        pred_path=tumor_v_pred_path,
        out_path=os.path.join(output_base, "tumV.nii.gz"),
        positive_label=1,
    )

    print("\nnnU-Net 分割任务处理完毕")


if __name__ == "__main__":
    patient_id = "EXAMPLE_CASE_001"
    run_nnunet_for_case(patient_id)
