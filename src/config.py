"""Shared project root and dataset paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CAD_PATH = PROJECT_ROOT / "data/cad/data/cad_v1_1.tsv"
CAD_DEV_PATH = PROJECT_ROOT / "data/cad/data/cad_v1_1_dev.tsv"
CAD_TEST_PATH = PROJECT_ROOT / "data/cad/data/cad_v1_1_test.tsv"

HURTLEX_PATH = PROJECT_ROOT / "data/hurtlex/lexica/EN/1.2/hurtlex_EN.tsv"

OUTPUT_DIR = PROJECT_ROOT / "artifacts"
