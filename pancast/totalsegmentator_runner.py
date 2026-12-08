import os
import sys
import shutil
import subprocess
from pathlib import Path


# 先做你当前区域级 LN 站位真正需要的 ROI
TARGET_ROIS = [
    "pancreas",
    "liver",
    "gallbladder",
    "stomach",
    "duodenum",
    "spleen",
    "aorta",
    "inferior_vena_cava",
    "portal_vein_and_splenic_vein",
    "kidney_left",
    "kidney_right",
    "vertebrae_L1",
    "vertebrae_L2",
    "vertebrae_L3",
]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _find_totalseg_command():
    """
    依次尝试：
    1. python -m totalsegmentator
    2. TotalSegmentator
    3. totalsegmentator
    """
    candidates = [
        [sys.executable, "-m", "totalsegmentator"],
        ["TotalSegmentator"],
        ["totalsegmentator"],
    ]

    for cmd in candidates:
        try:
            subprocess.run(
                cmd + ["--help"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            return cmd
        except Exception:
            pass

    raise RuntimeError(
        "未找到 TotalSegmentator 可执行命令。请先在当前环境中确认：\n"
        "1. 已安装 TotalSegmentator / totalsegmentator；\n"
        "2. 命令 `python -m totalsegmentator --help` 或 `TotalSegmentator --help` 可以正常运行；\n"
        "3. 当前运行 main_flexible.py 的环境，与安装 TotalSegmentator 的环境一致。"
    )


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def _phase_image_path(image_root: str, patient_id: str, phase: str) -> Path:
    return Path(image_root) / patient_id / f"Image_{phase}.nii.gz"


def _run_one_phase(
    image_path: Path,
    out_dir: Path,
    cmd_prefix,
    fast: bool = False,
) -> None:
    _ensure_dir(out_dir)

    cmd = list(cmd_prefix) + [
        "-i", str(image_path),
        "-o", str(out_dir),
        "--roi_subset",
        *TARGET_ROIS,
    ]

    # 你要更快时可以打开
    if fast:
        cmd.append("--fast")

    print(f"\n[TotalSegmentator] 开始处理: {image_path}")
    print(f"[TotalSegmentator] 输出目录: {out_dir}")
    print(f"[TotalSegmentator] ROI 数量: {len(TARGET_ROIS)}")

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )

    if proc.returncode != 0:
        err_tail = proc.stderr[-3000:] if proc.stderr else ""
        out_tail = proc.stdout[-3000:] if proc.stdout else ""
        raise RuntimeError(
            "TotalSegmentator 运行失败。\n"
            f"命令: {' '.join(cmd)}\n\n"
            f"stdout 尾部:\n{out_tail}\n\n"
            f"stderr 尾部:\n{err_tail}"
        )

    print("[TotalSegmentator] 完成")


def _export_compatibility_files(case_mask_root: Path, phase_dir: Path, phase: str) -> None:
    """
    为了兼容你现在工程里可能的多种读取方式：
    1. 保留相位目录：totalseg_A / totalseg_V
    2. 额外导出：
       - root/{roi}.nii.gz           （默认用 V 相位做通用器官读取）
       - root/{roi}_A.nii.gz
       - root/{roi}_V.nii.gz
    """
    for roi in TARGET_ROIS:
        src = phase_dir / f"{roi}.nii.gz"
        if not src.exists():
            continue

        # 相位专用副本
        dst_phase = case_mask_root / f"{roi}_{phase}.nii.gz"
        _copy_if_exists(src, dst_phase)

        # 对 V 相位，再额外复制一份无后缀版本，兼容旧读取逻辑
        if phase == "V":
            dst_root = case_mask_root / f"{roi}.nii.gz"
            _copy_if_exists(src, dst_root)


def run_totalseg_for_case(
    patient_id: str,
    image_root: str,
    mask_root: str,
    fast: bool = False,
) -> None:
    """
    读取：
      {image_root}/{patient_id}/Image_A.nii.gz
      {image_root}/{patient_id}/Image_V.nii.gz

    输出：
      {mask_root}/{patient_id}/totalseg_A/*.nii.gz
      {mask_root}/{patient_id}/totalseg_V/*.nii.gz

    额外兼容导出：
      {mask_root}/{patient_id}/{roi}.nii.gz      （V相位）
      {mask_root}/{patient_id}/{roi}_A.nii.gz
      {mask_root}/{patient_id}/{roi}_V.nii.gz
    """
    image_a = _phase_image_path(image_root, patient_id, "A")
    image_v = _phase_image_path(image_root, patient_id, "V")

    if not image_a.exists() and not image_v.exists():
        raise FileNotFoundError(
            f"A/V 期影像都不存在：\nA: {image_a}\nV: {image_v}"
        )

    case_mask_root = Path(mask_root) / patient_id
    _ensure_dir(case_mask_root)

    out_a = case_mask_root / "totalseg_A"
    out_v = case_mask_root / "totalseg_V"

    cmd_prefix = _find_totalseg_command()

    # A期
    if image_a.exists():
        _run_one_phase(
            image_path=image_a,
            out_dir=out_a,
            cmd_prefix=cmd_prefix,
            fast=fast,
        )
        _export_compatibility_files(case_mask_root, out_a, "A")
    else:
        print(f"[TotalSegmentator] 跳过 A期，未找到: {image_a}")

    # V期
    if image_v.exists():
        _run_one_phase(
            image_path=image_v,
            out_dir=out_v,
            cmd_prefix=cmd_prefix,
            fast=fast,
        )
        _export_compatibility_files(case_mask_root, out_v, "V")
    else:
        print(f"[TotalSegmentator] 跳过 V期，未找到: {image_v}")

    print(f"\n[TotalSegmentator] 病例完成: {patient_id}")
    print(f"[TotalSegmentator] 输出根目录: {case_mask_root}")


if __name__ == "__main__":
    # 仅用于手工测试
    run_totalseg_for_case(
        patient_id="601860250",
        image_root=r"./data\Image",
        mask_root=r"./data\Mask",
        fast=False,
    )