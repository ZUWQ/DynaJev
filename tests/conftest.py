"""Hermetic defaults for tests; no model service or actual key is required."""
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUARD = Path(__file__).resolve().parent / "offline_guard"


def pytest_sessionstart(session):
    # Set these before test collection imports model clients.
    os.environ.update(
        TYPESAFE_API_KEY="offline-test-key",
        DYNAJEV_GLM53_API_KEY="offline-glm-key",
        DYNAJEV_GLM53_FLASH_API_KEY="offline-flash-key",
        DYNAJEV_GLM53_BASE_URL="http://127.0.0.1:1/v1",
        DYNAJEV_GLM53_FLASH_BASE_URL="http://127.0.0.1:1/v1",
        DYNAJEV_LOCAL_MODEL_URL="http://127.0.0.1:1/v1",
        DYNAJEV_WALLCLOCK_API_KEY="offline-wall-key",
        DYNAJEV_WALLCLOCK_BASE_URL="http://127.0.0.1:1/v1",
        DYNAJEV_SKILL_API_KEY="offline-skill-key",
        OPENAI_API_KEY="offline-openai-key",
        GEMINI_API_KEY="offline-gemini-key",
        DEEPSEEK_API_KEY="offline-deepseek-key",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        SDL_VIDEODRIVER="dummy",
        SDL_AUDIODRIVER="dummy",
        PYGAME_HIDE_SUPPORT_PROMPT="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(GUARD), str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]
    )
    # sitecustomize is loaded automatically by fresh worker interpreters.
    spec = importlib.util.spec_from_file_location("dynajev_offline_guard", GUARD / "sitecustomize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
