from pathlib import Path

# Project root = parent of src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

ESCO_DIR = RAW_DIR / "ESCO_v1.2.1"
ONET_DIR = RAW_DIR / "onet"
SO_DIR = RAW_DIR / "stack-overflow-developer-survey-2025"

# Ensure folders exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
from pathlib import Path


DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

FIG_CH3 = PROJECT_ROOT / "figures" / "chapter3"
FIG_CH4 = PROJECT_ROOT / "figures" / "chapter4"

ART_SIM = PROJECT_ROOT / "artifacts" / "similarity"
ART_XAI = PROJECT_ROOT / "artifacts" / "xai"

for p in [FIG_CH3, FIG_CH4, ART_SIM, ART_XAI]:
    p.mkdir(parents=True, exist_ok=True)
