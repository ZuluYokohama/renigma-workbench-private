from pathlib import Path
import os
import sys


ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
STATE = Path(os.environ.get("RENIGMA_DATA_DIR", str(Path.home() / "Renigma Workbench")))
RUNS = STATE / "runs"
DATASETS = STATE / "datasets"


def initialize():
    for directory in (RUNS, DATASETS):
        directory.mkdir(parents=True, exist_ok=True)
