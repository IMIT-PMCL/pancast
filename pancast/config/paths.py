import os
from pathlib import Path


def _env_path(name: str, default: str | Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else Path(default)


# 根目录：默认仍兼容旧版 ./data；测试/部署时推荐设置 REPORT_BASE_DIR=./data
BASE_DIR = _env_path("REPORT_BASE_DIR", r"./data")

# 数据目录：可分别用环境变量覆盖
IMAGE_DIR = _env_path("REPORT_IMAGE_DIR", BASE_DIR / "Image")
MASK_DIR = _env_path("REPORT_MASK_DIR", BASE_DIR / "Mask")
META_DIR = _env_path("REPORT_META_DIR", BASE_DIR / "Meta")
DEBUG_CASE_DIR = _env_path("REPORT_DEBUG_CASE_DIR", BASE_DIR / "Debug")

# 模型目录
MODEL_DIR = _env_path("REPORT_MODEL_DIR", BASE_DIR / "model")
MERLIN_FINAL_MODEL_DIR = MODEL_DIR / "Merlin_Model"

# 输出目录：测试时推荐设置 REPORT_OUTPUT_DIR=./data\test_output
OUTPUT_DIR = _env_path("REPORT_OUTPUT_DIR", BASE_DIR / "output")
STRUCTURED_DIR = OUTPUT_DIR / "structured"
TEXT_DIR = OUTPUT_DIR / "text"
DEBUG_DIR = OUTPUT_DIR / "debug"
LOG_DIR = OUTPUT_DIR / "logs"

# 建立目录；Image/Mask 不在这里强制创建，避免误把路径拼错时静默生成空目录
for p in [OUTPUT_DIR, STRUCTURED_DIR, TEXT_DIR, DEBUG_DIR, LOG_DIR, META_DIR, DEBUG_CASE_DIR, MODEL_DIR]:
    p.mkdir(parents=True, exist_ok=True)
