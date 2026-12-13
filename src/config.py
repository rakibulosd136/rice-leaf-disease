"""Shared settings. Duijon-i ei file use kore, tai value bodlale dujon ke janiye dao."""
from pathlib import Path

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

# App e prediction er confidence ei value er niche hole "nishchit na" dekhabe
CONF_THRESHOLD = 0.60

EFFNET_MODEL_FILE = "efficientnetv2b0.keras"
CLASS_NAMES_FILE = "class_names.json"
