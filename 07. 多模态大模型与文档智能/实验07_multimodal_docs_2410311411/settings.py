"""Paths shared by every experiment script."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PREP_DIR = DATA_DIR / "preprocessed"
OUTPUT_DIR = ROOT / "outputs"

for folder in (RAW_DIR, PREP_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
