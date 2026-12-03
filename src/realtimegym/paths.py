"""Portable filesystem locations for DynaJev experiments."""
from __future__ import annotations

import os
from pathlib import Path


def configured(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = configured("DYNAJEV_ROOT", CODE_ROOT)
DATA_ROOT = configured("DYNAJEV_DATA_ROOT", PROJECT_ROOT / "data")
NEW_RUNS_ROOT = configured("DYNAJEV_NEW_RUNS_ROOT", DATA_ROOT / "runs")
RESOURCES_ROOT = configured("DYNAJEV_RESOURCES_ROOT", PROJECT_ROOT / "resources")
SKILLS_ROOT = RESOURCES_ROOT / "skills"
SHARED_RUNTIME = configured("DYNAJEV_RUNTIME_ROOT", PROJECT_ROOT)
MODEL_DIR = configured("RTR_MODEL_DIR", SHARED_RUNTIME / "models/Qwen3-14B-AWQ")
DEFAULT_V0_SKILLBOOK = configured("DYNAJEV_V0_SKILLBOOK", SKILLS_ROOT / "snake-v0.json")
DEFAULT_V1_SKILLBOOK = configured("DYNAJEV_V1_SKILLBOOK", SKILLS_ROOT / "snake-v1.json")
