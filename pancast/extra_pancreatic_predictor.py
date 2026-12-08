# -*- coding: utf-8 -*-
"""
Ollama 视觉大模型版胰外情况识别器（含胆管/胰管异常识别）

主入口函数保持不变：predict_extra_pancreatic_findings(image_v_path)

新增能力：
V8：增加胆囊类 LLM-only 发现的安全过滤，避免“胆囊结石/胆囊壁增厚/胆囊明显饱满”误报进入最终报告。
1. 识别胰管异常：中断 / 狭窄 / 扩张，可带“上游扩张”；
2. 识别胆管异常：中断 / 狭窄 / 扩张，可带“上游扩张”；
3. 结果会写回 extra_pancreatic_predictions["pancreatic_duct"] / ["bile_duct"]。

说明：
- 仍然使用门静脉期 NIfTI + 自动生成 montage + 本地 Ollama 视觉模型；
- 默认 sequential 模式：每张 montage 单独问一次，再合并结果，更稳定；
- 如果模型不支持图像或 Ollama 未启动，会返回 available=False，并把错误写入 error。
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "当前环境缺少 pillow，Ollama-VL 胰外识别需要生成 JPG 拼图。请先安装：pip install pillow"
    ) from e

from config.paths import DEBUG_DIR, MASK_DIR


OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get(
    "EXTRA_PANCREATIC_OLLAMA_MODEL",
    os.environ.get("OLLAMA_VL_MODEL", "qwen2.5vl:7b"),
)
OLLAMA_TIMEOUT_SEC = int(os.environ.get("EXTRA_PANCREATIC_OLLAMA_TIMEOUT", "300"))

WINDOW_CENTER = float(os.environ.get("EXTRA_PANCREATIC_WINDOW_CENTER", "50"))
WINDOW_WIDTH = float(os.environ.get("EXTRA_PANCREATIC_WINDOW_WIDTH", "350"))
MONTAGE_SLICES = int(os.environ.get("EXTRA_PANCREATIC_MONTAGE_SLICES", "8"))
MAX_LLM_IMAGES = int(os.environ.get("EXTRA_PANCREATIC_MAX_LLM_IMAGES", "7"))
LLM_CALL_MODE = os.environ.get("EXTRA_PANCREATIC_LLM_MODE", "sequential").strip().lower()
# batch 模式容易把 7 张大图一次性塞给 qwen2.5vl:7b，导致本地 Ollama 超时或空输出；
# 默认即使用户残留设置了 batch，也会自动降级为逐图 sequential。
FORCE_BATCH = os.environ.get("EXTRA_PANCREATIC_FORCE_BATCH", "0").strip().lower() in {"1", "true", "yes", "y"}
OLLAMA_API_MODE = os.environ.get("EXTRA_PANCREATIC_OLLAMA_API", "generate").strip().lower()
MONTAGE_CELL_SIZE = int(os.environ.get("EXTRA_PANCREATIC_CELL_SIZE", "192"))
PROMPT_PROFILE = os.environ.get("EXTRA_PANCREATIC_PROMPT_PROFILE", "balanced").strip().lower()

QWEN_LORA_PYTHON = os.environ.get(
    "EXTRA_PANCREATIC_QWEN_PYTHON",
    "python3",
)
QWEN_LORA_INFER_SCRIPT = os.environ.get(
    "EXTRA_PANCREATIC_QWEN_INFER_SCRIPT",
    str(Path(__file__).resolve().parent / "tools" / "qwen_lora_extra_infer.py"),
)
QWEN_LORA_MODEL = os.environ.get(
    "EXTRA_PANCREATIC_QWEN_MODEL",
    "./models/Qwen2.5-VL-7B-Instruct",
)
QWEN_LORA_ADAPTER = os.environ.get(
    "EXTRA_PANCREATIC_QWEN_LORA_ADAPTER",
    "./models/qwen_lora/final_lora_adapter",
)
QWEN_LORA_TIMEOUT_SEC = int(os.environ.get("EXTRA_PANCREATIC_QWEN_TIMEOUT", "900"))

DEFAULT_THRESHOLD = 0.5
# 胰外情况采用保守阈值，避免“所有病例都报可疑结节/胆囊异常”。
# sequential 模式下：通常需要多图支持；单图只有高置信且证据明确时才允许最终阳性。
MIN_POSITIVE_VOTES = int(os.environ.get("EXTRA_PANCREATIC_MIN_POSITIVE_VOTES", "2"))
TASK_MULTI_CONF = float(os.environ.get("EXTRA_PANCREATIC_MULTI_CONF", "0.60"))
TASK_HARD_CONF = float(os.environ.get("EXTRA_PANCREATIC_HARD_CONF", "0.85"))
EXTRA_ITEM_CONF_THRESHOLD = float(os.environ.get("EXTRA_PANCREATIC_EXTRA_ITEM_CONF", "0.65"))
EXTRA_ITEM_HARD_CONF = float(os.environ.get("EXTRA_PANCREATIC_EXTRA_ITEM_HARD_CONF", "0.90"))
DUCT_CONF_THRESHOLD = float(os.environ.get("EXTRA_PANCREATIC_DUCT_CONF", "0.60"))
ALLOW_STRING_EXTRA_ITEMS = os.environ.get("EXTRA_PANCREATIC_ALLOW_STRING_EXTRA_ITEMS", "0").strip() == "1"

DUCT_ABNORMAL_STATUS = {"中断", "狭窄", "扩张"}

TASK_DEFAULT_TEXT = {
    "label_liver_mets": "肝内多发转移瘤",
    "label_ln": "腹腔可疑肿大淋巴结显示",
    "label_ascites": "腹腔少量积液",
}


def _infer_case_id(image_path: str) -> str:
    norm = os.path.normpath(str(image_path))
    parent = os.path.dirname(norm)
    case_id = os.path.basename(parent)
    return case_id or "unknown_case"


def _read_nii_array(path: str) -> np.ndarray:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    return arr


def _read_mask_array(path: str) -> Optional[np.ndarray]:
    if not path or not os.path.exists(path):
        return None
    try:
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
        return (arr > 0).astype(np.uint8)
    except Exception:
        return None


def _candidate_paths(case_id: str, names: Sequence[str]) -> List[str]:
    case_mask_dir = Path(MASK_DIR) / case_id
    return [str(case_mask_dir / name) for name in names]


def _load_first_mask(case_id: str, names: Sequence[str], image_shape: Tuple[int, int, int]) -> Tuple[Optional[np.ndarray], Optional[str]]:
    for p in _candidate_paths(case_id, names):
        m = _read_mask_array(p)
        if m is None:
            continue
        if tuple(m.shape) != tuple(image_shape):
            continue
        return m, p
    return None, None


def _load_combined_mask(case_id: str, names: Sequence[str], image_shape: Tuple[int, int, int]) -> Tuple[Optional[np.ndarray], List[str]]:
    masks = []
    used = []
    for p in _candidate_paths(case_id, names):
        m = _read_mask_array(p)
        if m is None or tuple(m.shape) != tuple(image_shape):
            continue
        masks.append(m)
        used.append(p)
    if not masks:
        return None, []
    combined = np.zeros(image_shape, dtype=np.uint8)
    for m in masks:
        combined |= (m > 0).astype(np.uint8)
    return combined, used


def _window_to_uint8(arr: np.ndarray, center: float = WINDOW_CENTER, width: float = WINDOW_WIDTH) -> np.ndarray:
    low = center - width / 2.0
    high = center + width / 2.0
    x = np.clip(arr.astype(np.float32), low, high)
    x = (x - low) / max(high - low, 1e-6)
    return (x * 255.0).clip(0, 255).astype(np.uint8)


def _bbox_from_mask(mask: np.ndarray, pad_z: int = 2, pad_yx: int = 32) -> Optional[Tuple[int, int, int, int, int, int]]:
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return None
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    zmax, ymax, xmax = mask.shape
    z0 = max(0, int(z0) - pad_z)
    y0 = max(0, int(y0) - pad_yx)
    x0 = max(0, int(x0) - pad_yx)
    z1 = min(zmax, int(z1) + pad_z)
    y1 = min(ymax, int(y1) + pad_yx)
    x1 = min(xmax, int(x1) + pad_yx)
    return z0, z1, y0, y1, x0, x1


def _sample_indices_from_mask(mask: Optional[np.ndarray], depth: int, n: int) -> List[int]:
    if depth <= 0:
        return []
    if mask is not None and mask.any():
        z_idx = np.where(mask.reshape(mask.shape[0], -1).any(axis=1))[0]
        if len(z_idx) > 0:
            if len(z_idx) >= n:
                return [int(x) for x in np.linspace(z_idx[0], z_idx[-1], n).round()]
            return [int(x) for x in z_idx]

    lo = int(depth * 0.12)
    hi = int(depth * 0.88)
    if hi <= lo:
        lo, hi = 0, depth - 1
    return [int(x) for x in np.linspace(lo, hi, min(n, depth)).round()]


def _fit_slice_to_cell(img: Image.Image, cell_size: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (cell_size, cell_size), (0, 0, 0))
    scale = min(cell_size / w, cell_size / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    img = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (cell_size, cell_size), (0, 0, 0))
    canvas.paste(img, ((cell_size - nw) // 2, (cell_size - nh) // 2))
    return canvas


def _make_montage(
    vol_u8: np.ndarray,
    z_indices: Sequence[int],
    out_path: str,
    title: str,
    crop_yx: Optional[Tuple[int, int, int, int]] = None,
    grid_cols: int = 4,
    cell_size: int = MONTAGE_CELL_SIZE,
) -> str:
    z_indices = [int(z) for z in z_indices if 0 <= int(z) < vol_u8.shape[0]]
    if not z_indices:
        z_indices = _sample_indices_from_mask(None, vol_u8.shape[0], MONTAGE_SLICES)

    y0, y1, x0, x1 = 0, vol_u8.shape[1], 0, vol_u8.shape[2]
    if crop_yx is not None:
        y0, y1, x0, x1 = crop_yx

    slices = []
    for z in z_indices[:MONTAGE_SLICES]:
        sl = vol_u8[z, y0:y1, x0:x1]
        pil = Image.fromarray(sl).convert("L")
        pil = _fit_slice_to_cell(pil, cell_size)
        slices.append((z, pil))

    if not slices:
        raise ValueError("没有可用于生成 montage 的切片")

    rows = int(np.ceil(len(slices) / grid_cols))
    header_h = 36
    label_h = 18
    w = grid_cols * cell_size
    h = header_h + rows * (cell_size + label_h)
    canvas = Image.new("RGB", (w, h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("arial.ttf", 20)
        font_label = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()

    draw.text((10, 8), title, fill=(255, 255, 255), font=font_title)

    for i, (z, pil) in enumerate(slices):
        r = i // grid_cols
        c = i % grid_cols
        x = c * cell_size
        y = header_h + r * (cell_size + label_h)
        canvas.paste(pil, (x, y))
        draw.text((x + 6, y + cell_size + 2), f"slice {z}", fill=(230, 230, 230), font=font_label)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return out_path


def _save_extra_pancreatic_montages(image_v_path: str) -> Dict[str, object]:
    case_id = _infer_case_id(image_v_path)
    out_dir = Path(DEBUG_DIR) / case_id / "extra_llm_montage"
    out_dir.mkdir(parents=True, exist_ok=True)

    vol = _read_nii_array(image_v_path)
    vol_u8 = _window_to_uint8(vol)
    image_shape = tuple(vol.shape)

    created: List[str] = []
    mask_info: Dict[str, object] = {}

    overview_indices = _sample_indices_from_mask(None, vol.shape[0], MONTAGE_SLICES)
    overview_path = str(out_dir / "01_overview_portal_venous.jpg")
    _make_montage(vol_u8, overview_indices, overview_path, "Portal venous overview")
    created.append(overview_path)

    liver_mask, liver_mask_path = _load_first_mask(case_id, ["liver_V.nii.gz", "liver.nii.gz"], image_shape)
    if liver_mask is not None:
        bbox = _bbox_from_mask(liver_mask, pad_z=2, pad_yx=40)
        if bbox is not None:
            _, _, y0, y1, x0, x1 = bbox
            liver_indices = _sample_indices_from_mask(liver_mask, vol.shape[0], MONTAGE_SLICES)
            p = str(out_dir / "02_liver_roi.jpg")
            _make_montage(vol_u8, liver_indices, p, "Liver ROI", crop_yx=(y0, y1, x0, x1))
            created.append(p)
            mask_info["liver_mask"] = liver_mask_path

    peripancreatic_names = [
        "pancreas_V.nii.gz", "aorta_V.nii.gz", "inferior_vena_cava_V.nii.gz",
        "portal_vein_and_splenic_vein_V.nii.gz", "pancreas.nii.gz", "aorta.nii.gz",
    ]
    peri_mask, peri_used = _load_combined_mask(case_id, peripancreatic_names, image_shape)
    if peri_mask is not None:
        bbox = _bbox_from_mask(peri_mask, pad_z=4, pad_yx=80)
        if bbox is not None:
            _, _, y0, y1, x0, x1 = bbox
            peri_indices = _sample_indices_from_mask(peri_mask, vol.shape[0], MONTAGE_SLICES)
            p = str(out_dir / "03_peripancreatic_retroperitoneal_roi.jpg")
            _make_montage(vol_u8, peri_indices, p, "Peripancreatic / retroperitoneal ROI", crop_yx=(y0, y1, x0, x1))
            created.append(p)
            mask_info["peripancreatic_masks"] = peri_used

    pancreas_mask, pancreas_mask_path = _load_first_mask(case_id, ["pancreas_V.nii.gz", "pancreas.nii.gz"], image_shape)
    if pancreas_mask is not None:
        bbox = _bbox_from_mask(pancreas_mask, pad_z=4, pad_yx=70)
        if bbox is not None:
            _, _, y0, y1, x0, x1 = bbox
            pancreas_indices = _sample_indices_from_mask(pancreas_mask, vol.shape[0], MONTAGE_SLICES)
            p = str(out_dir / "04_pancreatic_duct_region.jpg")
            _make_montage(vol_u8, pancreas_indices, p, "Pancreatic duct region", crop_yx=(y0, y1, x0, x1))
            created.append(p)
            mask_info["pancreas_mask"] = pancreas_mask_path

    bile_names = [
        "gallbladder_V.nii.gz", "liver_V.nii.gz", "pancreas_V.nii.gz",
        "gallbladder.nii.gz", "liver.nii.gz", "pancreas.nii.gz",
    ]
    bile_mask, bile_used = _load_combined_mask(case_id, bile_names, image_shape)
    if bile_mask is not None:
        bbox = _bbox_from_mask(bile_mask, pad_z=4, pad_yx=75)
        if bbox is not None:
            _, _, y0, y1, x0, x1 = bbox
            bile_indices = _sample_indices_from_mask(bile_mask, vol.shape[0], MONTAGE_SLICES)
            p = str(out_dir / "05_bile_duct_hilar_region.jpg")
            _make_montage(vol_u8, bile_indices, p, "Bile duct / hilar region", crop_yx=(y0, y1, x0, x1))
            created.append(p)
            mask_info["bile_region_masks"] = bile_used

    gb_mask, gb_mask_path = _load_first_mask(case_id, ["gallbladder_V.nii.gz", "gallbladder.nii.gz"], image_shape)
    if gb_mask is not None:
        bbox = _bbox_from_mask(gb_mask, pad_z=3, pad_yx=60)
        if bbox is not None:
            _, _, y0, y1, x0, x1 = bbox
            gb_indices = _sample_indices_from_mask(gb_mask, vol.shape[0], MONTAGE_SLICES)
            p = str(out_dir / "06_gallbladder_roi.jpg")
            _make_montage(vol_u8, gb_indices, p, "Gallbladder ROI", crop_yx=(y0, y1, x0, x1))
            created.append(p)
            mask_info["gallbladder_mask"] = gb_mask_path

    kidney_names = [
        "kidney_left_V.nii.gz", "kidney_right_V.nii.gz",
        "kidney_left.nii.gz", "kidney_right.nii.gz",
    ]
    kidney_mask, kidney_used = _load_combined_mask(case_id, kidney_names, image_shape)
    if kidney_mask is not None:
        bbox = _bbox_from_mask(kidney_mask, pad_z=3, pad_yx=50)
        if bbox is not None:
            _, _, y0, y1, x0, x1 = bbox
            kidney_indices = _sample_indices_from_mask(kidney_mask, vol.shape[0], MONTAGE_SLICES)
            p = str(out_dir / "07_kidney_roi.jpg")
            _make_montage(vol_u8, kidney_indices, p, "Kidney ROI", crop_yx=(y0, y1, x0, x1))
            created.append(p)
            mask_info["kidney_masks"] = kidney_used

    adrenal_names = [
        "adrenal_gland_left_V.nii.gz", "adrenal_gland_right_V.nii.gz",
        "adrenal_left_V.nii.gz", "adrenal_right_V.nii.gz",
        "left_adrenal_gland_V.nii.gz", "right_adrenal_gland_V.nii.gz",
        "adrenal_gland_left.nii.gz", "adrenal_gland_right.nii.gz",
    ]
    adrenal_mask, adrenal_used = _load_combined_mask(case_id, adrenal_names, image_shape)
    if adrenal_mask is not None:
        bbox = _bbox_from_mask(adrenal_mask, pad_z=3, pad_yx=60)
        if bbox is not None:
            _, _, y0, y1, x0, x1 = bbox
            adrenal_indices = _sample_indices_from_mask(adrenal_mask, vol.shape[0], MONTAGE_SLICES)
            p = str(out_dir / "08_adrenal_roi.jpg")
            _make_montage(vol_u8, adrenal_indices, p, "Adrenal ROI", crop_yx=(y0, y1, x0, x1))
            created.append(p)
            mask_info["adrenal_masks"] = adrenal_used

    return {
        "case_id": case_id,
        "out_dir": str(out_dir),
        "montage_paths": created,
        "mask_info": mask_info,
    }


def _image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _infer_prompt_focus(montage_paths: Sequence[str]) -> Tuple[str, str]:
    """根据 montage 文件名给单图 sequential 调用更明确的任务焦点。"""
    names = " ".join([Path(p).name.lower() for p in montage_paths])
    if len(montage_paths) == 1:
        if "liver" in names:
            return "liver", "本次只重点判断肝脏、肝周/腹腔积液、右侧胸腔积液。看到肝内明确囊性低密度灶可写入 extra_items；看到多发转移样病灶才置 label_liver_mets=1。"
        if "gallbladder" in names:
            return "gallbladder", "本次只重点判断胆囊和胆道。胆囊结石只有在胆囊腔内明确高密度灶、且至少连续/多层可见时才写入；胆囊壁增厚只有在壁呈环形或局灶明显增厚时才写入；胆囊饱满/增大不要仅凭腔内液体或充盈状态判断，除非明显超过正常体积。胆囊类发现如果不非常确定，pred 必须为 0；胆管扩张/狭窄/中断才写入 bile_duct。"
        if "kidney" in names:
            return "kidney", "本次只重点判断双肾、肾盂肾盏、可见肾上腺区域。若肾内边界清楚的圆形/类圆形低密度不强化灶，应写入 extra_items 为肾囊肿或肾低密度灶；若肾盂肾盏扩张，应写肾积水。"
        if "adrenal" in names:
            return "adrenal", "本次只重点判断双侧肾上腺。只有看到明确侧别、局灶结节/增粗/占位时才写入 extra_items。"
        if "peripancreatic" in names or "retroperitoneal" in names:
            return "lymph_nodes", "本次只重点判断胰周、腹主动脉旁、腹膜后区域淋巴结和腹水。只有看到明确肿大、多发成簇、短径/大小或强化依据时，label_ln 才能为 1。"
        if "pancreatic_duct" in names:
            return "pancreatic_duct", "本次只重点判断胰管区域。若胰管中断、狭窄或扩张，写入 pancreatic_duct；若看不清则置 0。"
        if "bile_duct" in names or "hilar" in names:
            return "bile_duct", "本次只重点判断胆管、肝门区、胆囊和肝内胆管。若胆管/肝内胆管扩张、狭窄或中断，写入 bile_duct；胆囊明确异常可写入 extra_items。"
    return "overview", "本次是多区域/概览图，综合判断明显胰外阳性，不要输出无依据的泛化可疑项。"


def _build_prompt(montage_paths: Sequence[str]) -> str:
    names = [Path(p).name for p in montage_paths]
    image_list = "\n".join([f"- 图{i + 1}: {name}" for i, name in enumerate(names)])
    focus_key, focus_instruction = _infer_prompt_focus(montage_paths)

    profile_note = ""
    if PROMPT_PROFILE in {"sensitive", "loose", "recall"}:
        profile_note = """
当前采用 recall/sensitive 模式：对胆囊饱满/增大、肾囊肿、肝囊肿、胸腔积液、肾积水等常见明确胰外发现，宁可作为 extra_items 输出；但淋巴结、肾上腺结节、脾脏小结节仍必须有明确影像依据，不能泛化猜测。
""".strip()
    else:
        profile_note = "当前采用 balanced 模式：只输出图像上较明确的发现；不要因为任务列表里出现某结构就默认阳性。"

    return f"""
你是一名腹部增强CT门静脉期影像结构化助手。现在给你同一患者的一张或多张CT拼图，均由 NIfTI 门静脉期图像自动生成。

图像列表：
{image_list}

本轮任务焦点：{focus_key}
{focus_instruction}
{profile_note}

总体目标：辅助判断胰外情况以及胆管/胰管异常。重点关注：
1. 肝转移或可疑肝转移：肝内多发低密度灶、环形/进行性强化小结节等；
2. 腹腔/盆腔积液或腹水；
3. 胰周、腹主动脉旁、腹膜后、区域淋巴结异常；
4. 胆囊结石、胆囊壁增厚、胆囊炎相关改变、胆囊明显饱满/增大；但这些必须非常明确，不能把正常充盈胆囊误报为饱满，不能把肠内容物/血管钙化误报为胆囊结石；
5. 肾囊肿、肝囊肿、肾脏低密度不强化灶、脾大等常见胰外发现；
6. 肾上腺结节：需要看到侧别、大小、形态或局灶增粗等依据时才输出；
7. 脾脏小结节或其他明确胰外异常：需要看到局灶低密度/强化/大小/多发等依据时才输出；
8. 其他明确胰外发现，例如胸腔积液、肾积水、肠梗阻、腹膜结节等；
9. 胰管异常：判断“中断 / 狭窄 / 扩张”之一；如存在上游扩张，upstream_dilation 设为 1；
10. 胆管异常：判断“中断 / 狭窄 / 扩张”之一；如存在上游扩张，upstream_dilation 设为 1。

输出要求非常重要：
- 只能输出一个 JSON 对象，不要输出 Markdown，不要解释，不要加代码块。
- 如果本轮焦点图像清楚显示某个常见胰外发现，不要因为没有三维全序列就全部填 0；应输出相应 text 和 confidence。
- 对不在本轮图像焦点里的字段，可以设为 0。
- 对“小结节、肾上腺结节、淋巴结”这三类，必须有明确侧别/位置/大小/形态证据；没有证据时 pred 必须为 0。
- 对胆囊、肝囊肿、肾囊肿、腹水、胸腔积液、脾大、肾积水等常见胰外发现，只有图像较明确时才输出到 extra_items 或对应 label；胆囊结石/壁增厚/饱满尤其要保守。
- 尽量避免单独输出“可疑”二字；若文字中含“可疑/疑似/考虑”，必须同时写出具体影像依据。
- text 用中文放射科报告风格，尽量短，不要写最终诊断意见，不要写“建议结合临床”。
- extra_items 只写 label_liver_mets、label_ln、label_ascites 之外的胰外发现，例如胆囊、肾脏、肝囊肿、肾上腺、脾脏等。不要把肝转移、腹水、淋巴结、胆管、胰管再放进 extra_items。
- extra_items 必须是对象数组，每一项包含 pred、confidence、text、evidence。
- pancreatic_duct 和 bile_duct 的 text 最好写成类似“中断伴上游扩张”“狭窄伴上游扩张”“扩张”，可以不带“胰管/胆管”前缀。
- confidence 是你对该判断的置信度，范围 0 到 1。较明确写 0.6 到 0.9；没有把握写 0.0 到 0.4。

请严格按下面 JSON 结构输出：
{{
  "label_liver_mets": {{"pred": 0, "confidence": 0.0, "text": null}},
  "label_ln": {{"pred": 0, "confidence": 0.0, "text": null}},
  "label_ascites": {{"pred": 0, "confidence": 0.0, "text": null}},
  "pancreatic_duct": {{"pred": 0, "confidence": 0.0, "status": null, "upstream_dilation": 0, "text": null}},
  "bile_duct": {{"pred": 0, "confidence": 0.0, "status": null, "upstream_dilation": 0, "text": null}},
  "extra_items": [
    {{"pred": 0, "confidence": 0.0, "text": null, "evidence": null}}
  ],
  "quality_notes": []
}}
""".strip()

def _ollama_post_json(endpoint: str, payload: Dict[str, object]) -> Dict[str, object]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=f"{OLLAMA_BASE_URL}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT_SEC) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(
            f"Ollama 已连接，但 {endpoint} 返回 HTTP {e.code}: {err_body[:1200]}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"无法连接 Ollama：{OLLAMA_BASE_URL}。请确认 Ollama 正在运行，且已拉取模型 {OLLAMA_MODEL}。原始错误: {e}"
        ) from e

    try:
        return json.loads(body)
    except Exception as e:
        raise RuntimeError(f"Ollama 返回不是合法 JSON: {body[:1200]}") from e


def _call_ollama_vision_once(montage_paths: Sequence[str]) -> str:
    if not montage_paths:
        raise ValueError("没有可发送给 Ollama 的 montage 图像")

    used_paths = list(montage_paths)
    images = [_image_to_base64(p) for p in used_paths]
    prompt = _build_prompt(used_paths)
    options = {
        "temperature": 0.0,
        "top_p": 0.1,
        "num_ctx": 4096,
        "num_predict": 700,
    }

    def _call_generate() -> str:
        gen_payload = {
            "model": OLLAMA_MODEL,
            "stream": False,
            "prompt": prompt,
            "images": images,
            "format": "json",
            "options": options,
            "keep_alive": "10m",
        }
        obj = _ollama_post_json("/api/generate", gen_payload)
        content = obj.get("response", "")
        if isinstance(content, str) and content.strip():
            return content
        raise RuntimeError(f"/api/generate 返回为空: {str(obj)[:800]}")

    def _call_chat() -> str:
        chat_payload = {
            "model": OLLAMA_MODEL,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": images,
                }
            ],
            "format": "json",
            "options": options,
            "keep_alive": "10m",
        }
        obj = _ollama_post_json("/api/chat", chat_payload)
        content = obj.get("message", {}).get("content", "")
        if isinstance(content, str) and content.strip():
            return content
        raise RuntimeError(f"/api/chat 返回为空: {str(obj)[:800]}")

    errors = []
    # qwen2.5vl 在本地 Ollama 上通常 /api/generate 比 /api/chat 更稳定；
    # 但保留回退，兼容不同 Ollama 版本。
    if OLLAMA_API_MODE == "chat":
        order = [("/api/chat", _call_chat), ("/api/generate", _call_generate)]
    else:
        order = [("/api/generate", _call_generate), ("/api/chat", _call_chat)]

    for name, fn in order:
        try:
            return fn()
        except Exception as e:
            errors.append(f"{name} 错误: {e}")

    raise RuntimeError("Ollama 视觉调用失败。\n" + "\n".join(errors))

def _extract_json_object(text: str) -> Dict:
    raw = str(text or "").strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
    raw = re.sub(r"```$", "", raw).strip()

    try:
        return json.loads(raw)
    except Exception:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidate = raw[start:end + 1]
        return json.loads(candidate)

    raise ValueError(f"无法从 Ollama 输出中解析 JSON: {raw[:1000]}")


def _to_float(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _to_pred(x) -> int:
    try:
        return 1 if int(x) == 1 else 0
    except Exception:
        return 0


def _clean_report_text(text: object) -> Optional[str]:
    if not isinstance(text, str):
        return None
    s = text.strip().rstrip("。；; ")
    if not s:
        return None
    low = s.lower()
    if low in ["null", "none", "nan"]:
        return None
    negative_words = [
        "无", "未见", "未见明显异常", "正常", "无法判断", "不能判断",
        "不明确", "图像无法", "未显示", "未发现", "不支持",
    ]
    if s in negative_words or any(w in s for w in ["未见", "无明显", "无法判断", "不能判断", "未显示", "不支持"]):
        return None
    return s


def _has_specific_evidence(text: str) -> bool:
    """小结节/淋巴结类发现必须有侧别、大小、部位或明确形态依据。"""
    if not isinstance(text, str):
        return False
    if re.search(r"\d+(?:\.\d+)?\s*(?:cm|mm|厘米|毫米)", text, flags=re.IGNORECASE):
        return True
    evidence_terms = [
        "左", "右", "双侧", "多发", "大小", "直径", "短径", "长径",
        "增大", "肿大", "增粗", "低密度", "强化", "环形", "结石",
        "壁增厚", "积液", "腹水", "囊肿", "实性", "低强化",
        "高密度", "低密度灶", "连续", "多层", "液性",
    ]
    return any(t in text for t in evidence_terms)


def _is_high_risk_extra_text(text: str) -> bool:
    if not isinstance(text, str):
        return True
    return any(w in text for w in [
        "淋巴结", "腹膜后", "胰周", "肾上腺", "脾脏小结节", "脾小结节",
        "胆囊结石", "胆囊壁增厚", "胆囊炎", "胆囊泥沙", "胆囊饱满", "胆囊明显饱满",
    ])


def _is_generic_suspicious_text(text: str) -> bool:
    if not isinstance(text, str):
        return True
    s = text.strip().rstrip("。；; ")
    if not s:
        return True

    exact_bad = {
        "肾上腺结节可疑",
        "脾脏小结节可疑",
        "脾小结节可疑",
        "胰周/腹膜后区域淋巴结可疑",
        "胰周/腹膜后淋巴结可疑",
        "腹腔可疑肿大淋巴结显示",
        "腹腔淋巴结可疑",
        "淋巴结可疑",
        "腹腔可疑淋巴结显示",
    }
    if s in exact_bad:
        return True

    # 只拦截“泛泛可疑”句；如果有明确大小/多发/肿大/短径/部位等证据，则允许进入候选。
    vague = any(w in s for w in ["可疑", "疑似", "考虑", "可能"])
    high_risk = any(w in s for w in ["肾上腺", "脾脏小结节", "脾小结节", "淋巴结", "腹膜后", "胰周"])
    if vague and high_risk and not _has_specific_evidence(s):
        return True
    if high_risk and not _has_specific_evidence(s):
        return True
    return False


def _is_reportable_text(text: object, *, allow_vague_with_evidence: bool = False) -> Optional[str]:
    s = _clean_report_text(text)
    if not s:
        return None
    if _is_generic_suspicious_text(s):
        return None
    if any(w in s for w in ["可疑", "疑似", "考虑可能", "可能"]):
        if not allow_vague_with_evidence:
            return None
        if not _has_specific_evidence(s):
            return None
    return s


def _task_threshold(key: str) -> float:
    # 单张图/批量回退时的硬阳性阈值。
    # 腹水、肝转移、胆囊/肾囊肿等不应像淋巴结一样过度保守；
    # 淋巴结仍需要更高置信度和明确文字证据，避免全病例泛化阳性。
    if key == "label_ascites":
        return float(os.environ.get("EXTRA_PANCREATIC_ASCITES_HARD_CONF", "0.70"))
    if key == "label_liver_mets":
        return float(os.environ.get("EXTRA_PANCREATIC_LIVER_HARD_CONF", "0.80"))
    if key == "label_ln":
        return float(os.environ.get("EXTRA_PANCREATIC_LN_HARD_CONF", "0.88"))
    return TASK_HARD_CONF


def _task_default_text(key: str) -> str:
    return TASK_DEFAULT_TEXT.get(key, "")


def _task_candidate(item: object, key: str) -> Dict[str, object]:
    if not isinstance(item, dict):
        return {"pred": 0, "confidence": 0.0, "text": None}
    pred = _to_pred(item.get("pred", 0))
    conf = _to_float(item.get("confidence", item.get("prob", 0.0)), 0.0)
    conf = max(0.0, min(1.0, conf))
    text = _is_reportable_text(item.get("text"), allow_vague_with_evidence=True)

    # 不再用 default_text 把空 text 自动补成阳性。没有具体文字依据，不进入最终报告。
    if pred != 1 or conf < TASK_MULTI_CONF or not text:
        return {"pred": 0, "confidence": conf, "text": None}
    return {"pred": 1, "confidence": conf, "text": text}


def _merge_task_item(a: Dict[str, object], b: Dict[str, object]) -> Dict[str, object]:
    """保留兼容用：两项合并时不再一票阳性，只取置信度更高者。"""
    if not isinstance(a, dict):
        a = {}
    if not isinstance(b, dict):
        b = {}
    a_conf = _to_float(a.get("confidence", a.get("prob", 0.0)), 0.0)
    b_conf = _to_float(b.get("confidence", b.get("prob", 0.0)), 0.0)
    return b if b_conf > a_conf else a


def _merge_task_items_by_votes(items: Sequence[Dict[str, object]], key: str) -> Dict[str, object]:
    candidates = [_task_candidate(obj.get(key, {}) if isinstance(obj, dict) else {}, key) for obj in items]
    positives = [x for x in candidates if x.get("pred") == 1]
    if not positives:
        return {"pred": 0, "confidence": 0.0, "text": None}
    best = max(positives, key=lambda x: _to_float(x.get("confidence"), 0.0))
    best_conf = _to_float(best.get("confidence"), 0.0)
    enough_votes = len(positives) >= max(1, MIN_POSITIVE_VOTES) and best_conf >= TASK_MULTI_CONF
    hard_positive = best_conf >= _task_threshold(key)
    if not (enough_votes or hard_positive):
        return {"pred": 0, "confidence": best_conf, "text": None}
    return {"pred": 1, "confidence": best_conf, "text": best.get("text")}


def _extra_item_candidate(x: object) -> Optional[Dict[str, object]]:
    if isinstance(x, str):
        if not ALLOW_STRING_EXTRA_ITEMS:
            return None
        text = _is_reportable_text(x, allow_vague_with_evidence=True)
        if not text:
            return None
        return {"pred": 1, "confidence": EXTRA_ITEM_CONF_THRESHOLD, "text": text, "evidence": None}

    if isinstance(x, dict):
        pred = _to_pred(x.get("pred", 0))
        conf = _to_float(x.get("confidence", x.get("prob", 0.0)), 0.0)
        if pred != 1 or conf < EXTRA_ITEM_CONF_THRESHOLD:
            return None

        text = _is_reportable_text(x.get("text") or x.get("label"), allow_vague_with_evidence=True)
        evidence = _clean_report_text(x.get("evidence"))
        if not text:
            return None

        high_risk = any(w in text for w in ["肾上腺", "脾脏小结节", "脾小结节", "淋巴结", "腹膜后", "胰周"])
        if high_risk and not (_has_specific_evidence(text) or _has_specific_evidence(evidence or "")):
            return None
        return {
            "pred": 1,
            "confidence": conf,
            "text": text,
            "evidence": evidence,
        }

    return None


def _extra_item_to_text(x: object) -> Optional[str]:
    cand = _extra_item_candidate(x)
    if not cand:
        return None
    return cand.get("text")


def _merge_extra_item_candidates_by_votes(items: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for obj in items:
        if not isinstance(obj, dict):
            continue
        extra_list = obj.get("extra_items", [])
        if not isinstance(extra_list, list):
            continue
        for raw_item in extra_list:
            cand = _extra_item_candidate(raw_item)
            if not cand:
                continue
            text = str(cand.get("text") or "").strip().rstrip("。；; ")
            if not text:
                continue
            cand["text"] = text
            grouped.setdefault(text, []).append(cand)

    merged: List[Dict[str, object]] = []
    for text, candidates in grouped.items():
        best = max(candidates, key=lambda x: _to_float(x.get("confidence"), 0.0))
        best_conf = _to_float(best.get("confidence"), 0.0)
        votes = len(candidates)
        high_risk = _is_high_risk_extra_text(text)

        if high_risk:
            if votes < max(2, MIN_POSITIVE_VOTES) and best_conf < EXTRA_ITEM_HARD_CONF:
                continue

        evidence = best.get("evidence")
        merged.append({
            "pred": 1,
            "confidence": best_conf,
            "text": text,
            "evidence": evidence,
            "positive_votes": votes,
        })

    merged.sort(key=lambda x: (-_to_float(x.get("confidence"), 0.0), str(x.get("text") or "")))
    return merged


def _merge_duct_item(a: Dict[str, object], b: Dict[str, object]) -> Dict[str, object]:
    return _merge_task_item(a, b)


def _merge_duct_items_by_votes(items: Sequence[Dict[str, object]], key: str) -> Dict[str, object]:
    positives = []
    for obj in items:
        if not isinstance(obj, dict):
            continue
        item = obj.get(key, {})
        if not isinstance(item, dict):
            continue
        pred = _to_pred(item.get("pred", 0))
        conf = _to_float(item.get("confidence", item.get("prob", 0.0)), 0.0)
        text = _clean_report_text(item.get("text"))
        status = _clean_duct_status(item.get("status"))
        if status is None and text is not None:
            status = _clean_duct_status(text)
        if pred == 1 and conf >= DUCT_CONF_THRESHOLD and status in DUCT_ABNORMAL_STATUS:
            positives.append(item)
    if not positives:
        return {"pred": 0, "confidence": 0.0, "status": None, "upstream_dilation": 0, "text": None}
    best = max(positives, key=lambda x: _to_float(x.get("confidence", x.get("prob", 0.0)), 0.0))
    if len(positives) >= max(1, MIN_POSITIVE_VOTES) or _to_float(best.get("confidence", best.get("prob", 0.0)), 0.0) >= TASK_HARD_CONF:
        return best
    return {"pred": 0, "confidence": _to_float(best.get("confidence", best.get("prob", 0.0)), 0.0), "status": None, "upstream_dilation": 0, "text": None}


def _merge_llm_jsons(items: Sequence[Dict[str, object]]) -> Dict[str, object]:
    merged: Dict[str, object] = {
        "label_liver_mets": {"pred": 0, "confidence": 0.0, "text": None},
        "label_ln": {"pred": 0, "confidence": 0.0, "text": None},
        "label_ascites": {"pred": 0, "confidence": 0.0, "text": None},
        "pancreatic_duct": {"pred": 0, "confidence": 0.0, "status": None, "upstream_dilation": 0, "text": None},
        "bile_duct": {"pred": 0, "confidence": 0.0, "status": None, "upstream_dilation": 0, "text": None},
        "extra_items": [],
        "quality_notes": [],
    }

    valid_items = [obj for obj in items if isinstance(obj, dict)]
    for key in ["label_liver_mets", "label_ln", "label_ascites"]:
        merged[key] = _merge_task_items_by_votes(valid_items, key)
    for key in ["pancreatic_duct", "bile_duct"]:
        merged[key] = _merge_duct_items_by_votes(valid_items, key)

    merged["extra_items"] = _merge_extra_item_candidates_by_votes(valid_items)

    for obj in valid_items:
        qn = obj.get("quality_notes", [])
        if isinstance(qn, list):
            for x in qn:
                if isinstance(x, str) and x.strip():
                    merged["quality_notes"].append(x.strip())
    return merged



def _has_any_positive_payload(obj: Dict[str, object]) -> bool:
    """判断 LLM 合并后是否至少有一个可进入报告的胰外阳性。"""
    if not isinstance(obj, dict):
        return False
    for key in ["label_liver_mets", "label_ln", "label_ascites", "pancreatic_duct", "bile_duct"]:
        item = obj.get(key, {})
        if isinstance(item, dict) and _to_pred(item.get("pred", 0)) == 1 and _clean_report_text(item.get("text")):
            return True
    extra = obj.get("extra_items", [])
    return isinstance(extra, list) and any(_extra_item_to_text(x) for x in extra)


def _call_ollama_vision(montage_paths: Sequence[str]) -> Tuple[str, Dict[str, object]]:
    if not montage_paths:
        raise ValueError("没有可发送给 Ollama 的 montage 图像")

    used_paths = list(montage_paths)[:MAX_LLM_IMAGES]

    effective_mode = LLM_CALL_MODE
    batch_overridden = False
    if effective_mode == "batch" and not FORCE_BATCH:
        # 防止上一轮 CMD 里残留 set EXTRA_PANCREATIC_LLM_MODE=batch 后继续把本地 qwen2.5vl 压垮。
        effective_mode = "sequential"
        batch_overridden = True

    if effective_mode == "batch":
        batch_max = int(os.environ.get("EXTRA_PANCREATIC_BATCH_MAX_IMAGES", "3"))
        batch_paths = used_paths[:max(1, batch_max)]
        raw = _call_ollama_vision_once(batch_paths)
        return raw, _extract_json_object(raw)

    raw_pack = []
    json_pack = []
    errors = []
    for p in used_paths:
        try:
            raw = _call_ollama_vision_once([p])
            obj = _extract_json_object(raw)
            raw_pack.append({"image": str(p), "raw": raw})
            json_pack.append(obj)
        except Exception as e:
            errors.append(f"{Path(p).name}: {e}")

    if not json_pack:
        raise RuntimeError("所有 montage 图像均调用失败：\n" + "\n".join(errors[:8]))

    merged = _merge_llm_jsons(json_pack)
    batch_fallback_raw = None
    batch_fallback_json = None
    batch_fallback_error = None

    # V4 平衡策略：sequential 负责降低泛化假阳性；如果 sequential 被过滤到完全没有胰外阳性，
    # 再让模型一次性看全部 ROI 做 batch 回退，避免漏掉胆囊、肾囊肿、腹水等明确发现。
    enable_batch_fallback = os.environ.get("EXTRA_PANCREATIC_BATCH_FALLBACK", "0").strip().lower() in {"1", "true", "yes", "y"}
    if enable_batch_fallback and not _has_any_positive_payload(merged):
        try:
            batch_fallback_raw = _call_ollama_vision_once(used_paths)
            batch_fallback_json = _extract_json_object(batch_fallback_raw)
            merged = _merge_llm_jsons(json_pack + [batch_fallback_json])
        except Exception as e:
            batch_fallback_error = str(e)

    if errors:
        merged.setdefault("quality_notes", [])
        if isinstance(merged["quality_notes"], list):
            merged["quality_notes"].append("部分图像调用失败：" + " | ".join(errors[:3]))
    if batch_fallback_error:
        merged.setdefault("quality_notes", [])
        if isinstance(merged["quality_notes"], list):
            merged["quality_notes"].append("batch 回退失败：" + batch_fallback_error[:300])

    raw_summary = json.dumps(
        {
            "mode": "sequential",
            "requested_mode": LLM_CALL_MODE,
            "batch_overridden_to_sequential": batch_overridden,
            "used_images": used_paths,
            "positive_merge_policy": {
                "min_positive_votes": MIN_POSITIVE_VOTES,
                "multi_conf": TASK_MULTI_CONF,
                "hard_conf": TASK_HARD_CONF,
                "extra_item_conf": EXTRA_ITEM_CONF_THRESHOLD,
                "extra_item_hard_conf": EXTRA_ITEM_HARD_CONF,
                "duct_conf": DUCT_CONF_THRESHOLD,
                "allow_string_extra_items": ALLOW_STRING_EXTRA_ITEMS,
                "batch_fallback": enable_batch_fallback,
            },
            "per_image_raw": raw_pack,
            "batch_fallback_raw": batch_fallback_raw,
            "batch_fallback_json": batch_fallback_json,
            "batch_fallback_error": batch_fallback_error,
            "errors": errors,
            "merged": merged,
        },
        ensure_ascii=False,
    )
    return raw_summary, merged

def _normalize_task_item(item: object, default_text: str) -> Dict[str, object]:
    # default_text 参数保留接口兼容，但不再用于自动补阳性文字。
    if not isinstance(item, dict):
        return {"prob": None, "pred": 0, "threshold": DEFAULT_THRESHOLD, "text": None}

    pred = _to_pred(item.get("pred", 0))
    prob = _to_float(item.get("confidence", item.get("prob", None)), None)
    if prob is not None:
        prob = max(0.0, min(1.0, float(prob)))

    text = _is_reportable_text(item.get("text"), allow_vague_with_evidence=True)
    threshold = max(TASK_MULTI_CONF, DEFAULT_THRESHOLD)
    if pred != 1 or prob is None or prob < threshold or not text:
        return {"prob": prob, "pred": 0, "threshold": threshold, "text": None}

    return {"prob": prob, "pred": 1, "threshold": threshold, "text": text}


def _normalize_extra_items(items: object) -> List[str]:
    if not isinstance(items, list):
        return []
    out = []
    seen = set()
    for x in items:
        s = _extra_item_to_text(x)
        if not s:
            continue
        s = s.strip().rstrip("。；; ")
        if not s or s in seen or s in ["无", "未见", "未见明显异常"]:
            continue
        seen.add(s)
        out.append(s)
    return out


def _normalize_bool_like(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(int(v))
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ["1", "true", "yes", "y", "有", "是"]:
            return True
        if t in ["0", "false", "no", "n", "无", "否", "没有"]:
            return False
    return None


def _clean_duct_status(status: object) -> Optional[str]:
    if not isinstance(status, str):
        return None
    s = status.strip().rstrip("。；; ")
    if not s:
        return None
    if s in ["正常", "未见明显异常", "无异常", "无"]:
        return None
    if "中断" in s:
        return "中断"
    if "狭窄" in s:
        return "狭窄"
    if "扩张" in s:
        return "扩张"
    return s


def _compose_duct_text(label: str, status: Optional[str], upstream_dilation: Optional[bool], text: Optional[str]) -> Optional[str]:
    if isinstance(text, str):
        t = text.strip().rstrip("。；; ")
    else:
        t = None
    if t:
        if label not in t:
            if t.startswith("："):
                t = f"{label}{t}"
            else:
                t = f"{label}：{t}"
        return t

    if status not in DUCT_ABNORMAL_STATUS:
        return None
    out = f"{label}：{status}"
    if status != "扩张" and upstream_dilation is True:
        out += "伴上游扩张"
    return out


def _normalize_duct_item(item: object, label: str) -> Dict[str, object]:
    if not isinstance(item, dict):
        return {
            "prob": None,
            "pred": 0,
            "threshold": DEFAULT_THRESHOLD,
            "status": None,
            "upstream_dilation": None,
            "text": None,
        }

    pred = item.get("pred", 0)
    try:
        pred = int(pred)
    except Exception:
        pred = 0
    pred = 1 if pred == 1 else 0

    conf = item.get("confidence", item.get("prob", None))
    try:
        prob = float(conf) if conf is not None else None
    except Exception:
        prob = None
    if prob is not None:
        prob = max(0.0, min(1.0, prob))

    text = item.get("text", None)
    if isinstance(text, str):
        text = text.strip().rstrip("。；; ")
        if not text or text.lower() in ["null", "none", "无", "未见", "未见明显异常"]:
            text = None
    else:
        text = None

    status = _clean_duct_status(item.get("status", None))
    if status is None and text is not None:
        status = _clean_duct_status(text)

    upstream_dilation = _normalize_bool_like(item.get("upstream_dilation", None))
    if upstream_dilation is None and isinstance(text, str) and ("上游扩张" in text or "伴上游扩张" in text):
        upstream_dilation = True

    if status in DUCT_ABNORMAL_STATUS:
        pred = 1
    else:
        pred = 0

    if prob is None or prob < DUCT_CONF_THRESHOLD:
        pred = 0

    if pred == 0:
        return {
            "prob": prob,
            "pred": 0,
            "threshold": DEFAULT_THRESHOLD,
            "status": None,
            "upstream_dilation": None,
            "text": None,
        }

    full_text = _compose_duct_text(label, status, upstream_dilation, text)
    return {
        "prob": prob,
        "pred": 1,
        "threshold": DEFAULT_THRESHOLD,
        "status": status,
        "upstream_dilation": upstream_dilation,
        "text": full_text,
    }


def _empty_result(image_v_path: Optional[str]) -> Dict[str, object]:
    return {
        "available": False,
        "method": "ollama_vl",
        "model": OLLAMA_MODEL,
        "ollama_base_url": OLLAMA_BASE_URL,
        "image_path": image_v_path,
        "label_ln": {"prob": None, "pred": 0, "threshold": DEFAULT_THRESHOLD, "text": None},
        "label_liver_mets": {"prob": None, "pred": 0, "threshold": DEFAULT_THRESHOLD, "text": None},
        "label_ascites": {"prob": None, "pred": 0, "threshold": DEFAULT_THRESHOLD, "text": None},
        "pancreatic_duct": {"prob": None, "pred": 0, "threshold": DEFAULT_THRESHOLD, "status": None, "upstream_dilation": None, "text": None},
        "bile_duct": {"prob": None, "pred": 0, "threshold": DEFAULT_THRESHOLD, "status": None, "upstream_dilation": None, "text": None},
        "extra_items": [],
        "quality_notes": [],
        "montage_paths": [],
        "mask_info": {},
        "raw_response": "",
        "llm_json": {},
        "error": "",
    }



def _mask_volume_ml(mask_path: Optional[str], image_path: Optional[str]) -> Optional[float]:
    if not mask_path or not image_path or not os.path.exists(mask_path) or not os.path.exists(image_path):
        return None
    try:
        img = sitk.ReadImage(str(image_path))
        m = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path))) > 0
        spacing = img.GetSpacing()  # x,y,z mm
        voxel_ml = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0
        return round(float(m.sum()) * voxel_ml, 2)
    except Exception:
        return None


def _append_unique_text(items: List[str], text: str) -> None:
    text = _clean_report_text(text)
    if not text:
        return
    text = text.strip().rstrip("。；; ")
    for old in items:
        if text == old or text in old or old in text:
            return
    items.append(text)


def _filter_unreliable_extra_items_with_mask_support(result: Dict[str, object], image_v_path: str) -> None:
    """过滤低可靠性的 LLM-only 胰外条目。

    胆囊相关发现是 qwen2.5vl 在低分辨率 montage 上最容易过报的一类：
    - “胆囊明显饱满/增大”必须由胆囊 mask 体积支持；
    - “胆囊结石/胆囊壁增厚”默认不直接进入最终报告，只记录到 rejected_extra_items，
      如已人工验证当前模型在本院数据上可靠，可用环境变量放开。
    """
    extra = result.get("extra_items")
    if not isinstance(extra, list) or not extra:
        return

    mask_info = result.get("mask_info", {}) if isinstance(result.get("mask_info", {}), dict) else {}
    gb_path = mask_info.get("gallbladder_mask")
    gb_vol = _mask_volume_ml(gb_path, image_v_path)
    gb_threshold = float(os.environ.get("EXTRA_PANCREATIC_GB_ENLARGE_ML", "70"))

    allow_llm_gb_distension = os.environ.get(
        "EXTRA_PANCREATIC_ALLOW_LLM_GB_DISTENSION", "0"
    ).strip().lower() in {"1", "true", "yes", "y"}
    allow_llm_gb_stone_wall = os.environ.get(
        "EXTRA_PANCREATIC_ALLOW_LLM_GALLBLADDER_FINDINGS", "0"
    ).strip().lower() in {"1", "true", "yes", "y"}

    kept: List[str] = []
    rejected: List[Dict[str, object]] = []

    for item in extra:
        s = _clean_report_text(item)
        if not s:
            continue
        s = s.strip().rstrip("。；; ")

        is_gb_distension = any(t in s for t in ["胆囊明显饱满", "胆囊饱满", "胆囊增大", "胆囊体积增大"])
        is_gb_stone_wall = any(t in s for t in ["胆囊结石", "胆囊壁增厚", "胆囊炎", "胆囊泥沙"])

        if is_gb_distension:
            if allow_llm_gb_distension or (gb_vol is not None and gb_vol >= gb_threshold):
                kept.append(s)
            else:
                rejected.append({
                    "text": s,
                    "reason": f"胆囊饱满/增大缺少体积支持；当前胆囊体积约{gb_vol}ml，阈值{gb_threshold}ml",
                })
            continue

        if is_gb_stone_wall and not allow_llm_gb_stone_wall:
            rejected.append({
                "text": s,
                "reason": "胆囊结石/胆囊壁增厚为低分辨率 montage 上的 LLM-only 判断，默认不进入最终报告；如需放开，设置 EXTRA_PANCREATIC_ALLOW_LLM_GALLBLADDER_FINDINGS=1",
            })
            continue

        kept.append(s)

    # 去重
    out: List[str] = []
    for s in kept:
        if s not in out:
            out.append(s)
    result["extra_items"] = out
    if rejected:
        result["rejected_extra_items"] = rejected


def _apply_simple_mask_fallbacks(result: Dict[str, object], image_v_path: str) -> None:
    """非常保守的 mask 几何兜底。只补充低风险、可由分割体积支持的发现。"""
    if os.environ.get("EXTRA_PANCREATIC_MASK_FALLBACK", "1").strip().lower() not in {"1", "true", "yes", "y"}:
        return
    mask_info = result.get("mask_info", {}) if isinstance(result.get("mask_info", {}), dict) else {}
    extra = result.get("extra_items")
    if not isinstance(extra, list):
        extra = []
        result["extra_items"] = extra

    # 胆囊体积兜底：仅在体积明显增大时输出，避免正常胆囊被泛化成异常。
    gb_path = mask_info.get("gallbladder_mask")
    gb_vol = _mask_volume_ml(gb_path, image_v_path)
    if gb_vol is not None:
        result.setdefault("mask_fallback", {})
        if isinstance(result["mask_fallback"], dict):
            result["mask_fallback"]["gallbladder_volume_ml"] = gb_vol
        threshold = float(os.environ.get("EXTRA_PANCREATIC_GB_ENLARGE_ML", "70"))
        if gb_vol >= threshold:
            _append_unique_text(extra, f"胆囊体积增大（约{gb_vol:.0f}ml）")


def _qwen_lora_should_run() -> bool:
    backend = os.environ.get("EXTRA_PANCREATIC_VL_BACKEND", "auto").strip().lower()
    if backend in {"ollama", "ollama_vl"}:
        return False
    if backend in {"qwen", "qwen_lora", "qwen-vl-lora"}:
        return True
    return Path(QWEN_LORA_PYTHON).exists() and Path(QWEN_LORA_INFER_SCRIPT).exists() and Path(QWEN_LORA_ADAPTER).exists()


def _call_qwen_lora_vision(montage_paths: Sequence[str]) -> Tuple[str, Dict[str, object]]:
    if not montage_paths:
        raise ValueError("没有可发送给 Qwen-VL+LoRA 的 montage 图像")
    cmd = [
        QWEN_LORA_PYTHON,
        QWEN_LORA_INFER_SCRIPT,
        "--model",
        QWEN_LORA_MODEL,
        "--adapter",
        QWEN_LORA_ADAPTER,
        "--max-new-tokens",
        os.environ.get("EXTRA_PANCREATIC_QWEN_MAX_NEW_TOKENS", "768"),
        "--images",
        *[str(p) for p in montage_paths[:MAX_LLM_IMAGES]],
    ]
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=QWEN_LORA_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Qwen-VL+LoRA 胰外识别失败："
            + (proc.stderr or proc.stdout or f"returncode={proc.returncode}")[:2000]
        )
    payload = json.loads(proc.stdout)
    raw = str(payload.get("raw_response", ""))
    pred = payload.get("pred_json")
    if not isinstance(pred, dict):
        pred = _extract_json_object(raw)
    return raw, pred


def _qwen_conf(item: object) -> float:
    if not isinstance(item, dict):
        return 0.0
    return _to_float(item.get("confidence", item.get("prob", 0.0)), 0.0)


def _qwen_evidence(item: object) -> Optional[str]:
    if not isinstance(item, dict):
        return None
    return _clean_report_text(item.get("evidence") or item.get("text") or item.get("status"))


def _qwen_status(item: object) -> str:
    if not isinstance(item, dict):
        return "negative"
    value = str(item.get("status", "")).strip().lower()
    positive_values = {"1", "+", "true", "yes", "positive", "有", "阳性", "远处转移"}
    negative_values = {"0", "-", "false", "no", "negative", "无", "阴性", "未见", "未见明显异常"}
    suspicious_values = {"-1", "suspicious", "可疑", "疑似", "待排", "显示"}
    if value in positive_values:
        return "positive"
    if value in negative_values:
        return "negative"
    if value in suspicious_values:
        return "suspicious"
    if any(k in value for k in ["未见", "无明显", "正常", "阴性"]):
        return "negative"
    if any(k in value for k in ["可疑", "疑似", "待排"]):
        return "suspicious"
    if any(k in value for k in ["转移", "肿大", "扩张", "增宽", "中断", "截断", "狭窄", "积液", "腹水", "结节", "增粗", "异常"]):
        return "positive"
    return "negative"


def _qwen_label_item(item: object, default_text: str) -> Dict[str, object]:
    status = _qwen_status(item)
    conf = _qwen_conf(item)
    evidence = _qwen_evidence(item)
    pred = 1 if status == "positive" and conf >= DEFAULT_THRESHOLD else 0
    if status == "suspicious" and conf >= TASK_MULTI_CONF and evidence and _has_specific_evidence(evidence):
        pred = 1
    return {
        "prob": conf,
        "pred": pred,
        "threshold": DEFAULT_THRESHOLD,
        "text": (evidence or default_text) if pred == 1 else None,
    }


def _qwen_duct_item(item: object, label: str) -> Dict[str, object]:
    status_value = _qwen_status(item)
    conf = _qwen_conf(item)
    evidence = _qwen_evidence(item)
    duct_status = _clean_duct_status(evidence) if evidence else None
    if duct_status and duct_status not in DUCT_ABNORMAL_STATUS:
        duct_status = None
    # Generic biliary obstruction text is too often over-called by VLM;
    # require explicit dilation/stenosis/interruption evidence.
    upstream = True if evidence and "上游扩张" in evidence else None
    pred = 1 if status_value == "positive" and conf >= DUCT_CONF_THRESHOLD and duct_status in DUCT_ABNORMAL_STATUS else 0
    text = _compose_duct_text(label, duct_status, upstream, None) if pred == 1 else None
    return {
        "prob": conf,
        "pred": pred,
        "threshold": DEFAULT_THRESHOLD,
        "status": duct_status if pred == 1 else None,
        "upstream_dilation": upstream if pred == 1 else None,
        "text": text,
    }


def _convert_qwen_lora_json(llm_json: Dict[str, object]) -> Dict[str, object]:
    extra_items: List[str] = []
    adrenal = llm_json.get("adrenal_lesion", {})
    if _qwen_status(adrenal) == "positive" and _qwen_conf(adrenal) >= EXTRA_ITEM_CONF_THRESHOLD:
        text = _qwen_evidence(adrenal)
        if text:
            extra_items.append(text)

    return {
        "label_liver_mets": _qwen_label_item(
            llm_json.get("liver_metastasis", {}),
            TASK_DEFAULT_TEXT["label_liver_mets"],
        ),
        "label_ln": _qwen_label_item(
            llm_json.get("lymph_node_enlargement", {}),
            TASK_DEFAULT_TEXT["label_ln"],
        ),
        "label_ascites": _qwen_label_item(
            llm_json.get("ascites", {}),
            TASK_DEFAULT_TEXT["label_ascites"],
        ),
        "pancreatic_duct": _qwen_duct_item(
            llm_json.get("pancreatic_duct_abnormality", {}),
            label="胰管",
        ),
        "bile_duct": _qwen_duct_item(
            llm_json.get("bile_duct_dilation", {}),
            label="胆管",
        ),
        "extra_items": extra_items,
    }


def predict_extra_pancreatic_findings(image_v_path: Optional[str]):
    result = _empty_result(image_v_path)

    if os.environ.get("REPORT_SKIP_EXTRA_PANCREATIC_VL", "0").strip().lower() in {"1", "true", "yes", "y"}:
        result["error"] = "已按 REPORT_SKIP_EXTRA_PANCREATIC_VL=1 跳过 Ollama-VL 胰外识别"
        return result

    if image_v_path is None or (not os.path.exists(str(image_v_path))):
        result["error"] = "image_v_path 不存在"
        return result

    try:
        montage_obj = _save_extra_pancreatic_montages(str(image_v_path))
        montage_paths = montage_obj.get("montage_paths", []) or []
        result["montage_paths"] = montage_paths
        result["mask_info"] = montage_obj.get("mask_info", {}) or {}

        if _qwen_lora_should_run():
            raw, llm_json = _call_qwen_lora_vision(montage_paths)
            result["method"] = "qwen_vl_lora"
            result["model"] = QWEN_LORA_MODEL
            result["qwen_lora_adapter"] = QWEN_LORA_ADAPTER
            result["raw_response"] = raw
            result["llm_json"] = llm_json
            converted = _convert_qwen_lora_json(llm_json)
            result.update(converted)
            _apply_simple_mask_fallbacks(result, str(image_v_path))
            _filter_unreliable_extra_items_with_mask_support(result, str(image_v_path))
            result["quality_notes"] = [
                "Qwen-VL+LoRA 先识别胰外情况，后续由 Kimi 参考该结构化结果生成最终表述。"
            ]
            result["available"] = True
            result["runtime_sec"] = None
            return result

        raw, llm_json = _call_ollama_vision(montage_paths)
        result["raw_response"] = raw
        result["llm_json"] = llm_json

        result["label_liver_mets"] = _normalize_task_item(
            llm_json.get("label_liver_mets", {}),
            TASK_DEFAULT_TEXT["label_liver_mets"],
        )
        result["label_ln"] = _normalize_task_item(
            llm_json.get("label_ln", {}),
            TASK_DEFAULT_TEXT["label_ln"],
        )
        result["label_ascites"] = _normalize_task_item(
            llm_json.get("label_ascites", {}),
            TASK_DEFAULT_TEXT["label_ascites"],
        )
        result["pancreatic_duct"] = _normalize_duct_item(
            llm_json.get("pancreatic_duct", {}),
            label="胰管",
        )
        result["bile_duct"] = _normalize_duct_item(
            llm_json.get("bile_duct", {}),
            label="胆管",
        )
        result["extra_items"] = _normalize_extra_items(llm_json.get("extra_items", []))
        _apply_simple_mask_fallbacks(result, str(image_v_path))
        _filter_unreliable_extra_items_with_mask_support(result, str(image_v_path))
        qn = llm_json.get("quality_notes", [])
        result["quality_notes"] = qn if isinstance(qn, list) else []

        # 标记“模型有效调用但全部阴性”，方便区分代码失败与模型没识别出来。
        if not any([
            result["label_liver_mets"].get("pred") == 1,
            result["label_ln"].get("pred") == 1,
            result["label_ascites"].get("pred") == 1,
            result["pancreatic_duct"].get("pred") == 1,
            result["bile_duct"].get("pred") == 1,
            bool(result.get("extra_items")),
        ]):
            result.setdefault("quality_notes", [])
            if isinstance(result["quality_notes"], list):
                result["quality_notes"].append("Ollama-VL 已成功调用，但所有胰外项目均判为阴性；如临床认为漏检，请检查 montage 或改用 EXTRA_PANCREATIC_PROMPT_PROFILE=sensitive。")

        result["available"] = True
        result["runtime_sec"] = None
        return result

    except Exception as e:
        result["error"] = str(e)
        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="测试 Ollama-VL 胰外情况识别器")
    parser.add_argument("image_v_path", type=str, help="Image_V.nii.gz 路径")
    args = parser.parse_args()

    t0 = time.perf_counter()
    pred = predict_extra_pancreatic_findings(args.image_v_path)
    pred["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(pred, ensure_ascii=False, indent=2))
