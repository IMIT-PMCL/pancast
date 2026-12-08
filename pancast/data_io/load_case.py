import os
import SimpleITK as sitk

from config.paths import IMAGE_DIR, MASK_DIR


def read_nii(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在: {path}")

    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)  # z, y, x

    return {
        "sitk": img,
        "array": arr,
        "spacing": img.GetSpacing(),   # x, y, z
        "origin": img.GetOrigin(),
        "direction": img.GetDirection(),
        "size": img.GetSize(),         # x, y, z
        "path": path
    }


def load_case(case_id):
    image_case_dir = IMAGE_DIR / case_id
    mask_case_dir = MASK_DIR / case_id

    case_data = {
        "case_id": case_id,
        "image_A": None,
        "image_V": None,
        "masks_A": {},
        "masks_V": {},
        "arteries": {},
        "veins": {}
    }

    image_a_path = image_case_dir / "Image_A.nii.gz"
    image_v_path = image_case_dir / "Image_V.nii.gz"

    if image_a_path.exists():
        case_data["image_A"] = read_nii(str(image_a_path))
    if image_v_path.exists():
        case_data["image_V"] = read_nii(str(image_v_path))

    organ_a_map = {
        "duodenum": "duodenum_A.nii.gz",
        "gallbladder": "gallbladder_A.nii.gz",
        "liver": "liver_A.nii.gz",
        "pancreas": "pancreas_A.nii.gz",
        "spleen": "spleen_A.nii.gz",
        "stomach": "stomach_A.nii.gz",
        "tumor": "tumA.nii.gz",
        # 站位规则 landmarks
        "aorta": "aorta_A.nii.gz",
        "inferior_vena_cava": "inferior_vena_cava_A.nii.gz",
        "portal_vein_and_splenic_vein": "portal_vein_and_splenic_vein_A.nii.gz",
        "kidney_left": "kidney_left_A.nii.gz",
        "kidney_right": "kidney_right_A.nii.gz",
        "vertebrae_L1": "vertebrae_L1_A.nii.gz",
        "vertebrae_L2": "vertebrae_L2_A.nii.gz",
        "vertebrae_L3": "vertebrae_L3_A.nii.gz",
    }

    organ_v_map = {
        "duodenum": "duodenum_V.nii.gz",
        "gallbladder": "gallbladder_V.nii.gz",
        "liver": "liver_V.nii.gz",
        "pancreas": "pancreas_V.nii.gz",
        "spleen": "spleen_V.nii.gz",
        "stomach": "stomach_V.nii.gz",
        "tumor": "tumV.nii.gz",
        # 站位规则 landmarks
        "aorta": "aorta_V.nii.gz",
        "inferior_vena_cava": "inferior_vena_cava_V.nii.gz",
        "portal_vein_and_splenic_vein": "portal_vein_and_splenic_vein_V.nii.gz",
        "kidney_left": "kidney_left_V.nii.gz",
        "kidney_right": "kidney_right_V.nii.gz",
        "vertebrae_L1": "vertebrae_L1_V.nii.gz",
        "vertebrae_L2": "vertebrae_L2_V.nii.gz",
        "vertebrae_L3": "vertebrae_L3_V.nii.gz",
    }

    artery_map = {
        "SMA": "SMA.nii.gz",
        "CA": "CA.nii.gz",
        "CHA": "CHA.nii.gz",
        "SA": "SA.nii.gz",
        # 肝动脉变异识别需要：肝左/肝右动脉。
        "LHA": "LHA.nii.gz",
        "RHA": "RHA.nii.gz",
        # 下面是可选预留：以后如果补了模型或手工 mask，规则会自动使用。
        "LGA": "LGA.nii.gz",
        "PHA": "PHA.nii.gz",
        "GDA": "GDA.nii.gz",
    }

    vein_map = {
        "PV": "PV.nii.gz",
        "SMV": "SMV.nii.gz",
        "SV": "SV.nii.gz",
        "Confluence": "Confluence.nii.gz",
    }

    for name, fname in organ_a_map.items():
        p = mask_case_dir / fname
        if p.exists():
            case_data["masks_A"][name] = read_nii(str(p))

    for name, fname in organ_v_map.items():
        p = mask_case_dir / fname
        if p.exists():
            case_data["masks_V"][name] = read_nii(str(p))

    for name, fname in artery_map.items():
        p = mask_case_dir / fname
        if p.exists():
            case_data["arteries"][name] = read_nii(str(p))

    for name, fname in vein_map.items():
        p = mask_case_dir / fname
        if p.exists():
            case_data["veins"][name] = read_nii(str(p))

    return case_data
