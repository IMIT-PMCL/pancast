import math


def _same_tuple_tol(a, b, tol=1e-5):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if not math.isclose(float(x), float(y), rel_tol=tol, abs_tol=tol):
            return False
    return True


def check_same_space(image_dict, mask_dict, tol=1e-5):
    if image_dict is None or mask_dict is None:
        return False, "image或mask为空"

    img = image_dict["sitk"]
    msk = mask_dict["sitk"]

    if not _same_tuple_tol(img.GetSize(), msk.GetSize(), tol=0):
        return False, f"size不一致: image={img.GetSize()}, mask={msk.GetSize()}"

    if not _same_tuple_tol(img.GetSpacing(), msk.GetSpacing(), tol=tol):
        return False, f"spacing不一致: image={img.GetSpacing()}, mask={msk.GetSpacing()}"

    if not _same_tuple_tol(img.GetOrigin(), msk.GetOrigin(), tol=tol):
        return False, f"origin不一致: image={img.GetOrigin()}, mask={msk.GetOrigin()}"

    if not _same_tuple_tol(img.GetDirection(), msk.GetDirection(), tol=tol):
        return False, f"direction不一致: image={img.GetDirection()}, mask={msk.GetDirection()}"

    return True, "ok"


def validate_case(case_data):
    warnings = []
    missing = []

    if case_data["image_A"] is None:
        missing.append("Image_A")
    if case_data["image_V"] is None:
        missing.append("Image_V")

    if "tumor" not in case_data["masks_A"]:
        missing.append("tumA")
    if "tumor" not in case_data["masks_V"]:
        missing.append("tumV")

    if "pancreas" not in case_data["masks_A"]:
        missing.append("pancreas_A")
    if "pancreas" not in case_data["masks_V"]:
        missing.append("pancreas_V")

    # 动脉期器官与 Image_A 一致性
    if case_data["image_A"] is not None:
        for name, msk in case_data["masks_A"].items():
            ok, msg = check_same_space(case_data["image_A"], msk)
            if not ok:
                warnings.append(f"{name}_A 空间不一致: {msg}")

        for name, msk in case_data["arteries"].items():
            ok, msg = check_same_space(case_data["image_A"], msk)
            if not ok:
                warnings.append(f"{name} 空间不一致: {msg}")

    # 门脉期器官与 Image_V 一致性
    if case_data["image_V"] is not None:
        for name, msk in case_data["masks_V"].items():
            ok, msg = check_same_space(case_data["image_V"], msk)
            if not ok:
                warnings.append(f"{name}_V 空间不一致: {msg}")

        for name, msk in case_data["veins"].items():
            ok, msg = check_same_space(case_data["image_V"], msk)
            if not ok:
                warnings.append(f"{name} 空间不一致: {msg}")

    ok = len(missing) == 0 and len(warnings) == 0

    return {
        "ok": ok,
        "missing": missing,
        "warnings": warnings
    }