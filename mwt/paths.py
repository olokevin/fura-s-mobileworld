"""Locations shared by the scripts. Override via config.env or environment variables."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

MWT_DIR = Path(__file__).resolve().parents[1]  # fura-s-mobileworld/
REPO = MWT_DIR
WORKERS = MWT_DIR / "workers"
METHODS = MWT_DIR / "methods"

# MobileWorld venv: episodes, ES / ZO-PG / eval drivers.
# vLLM/fura venv: vLLM ES servers and the BP trainer.
MW_PY = os.environ.get("MW_PY", sys.executable)
FURA_PY = os.environ.get("FURA_PY", sys.executable)
VLLM_BIN = os.environ.get("VLLM_BIN", shutil.which("vllm") or str(Path(FURA_PY).with_name("vllm")))
MODEL = os.environ.get("MWT_MODEL", os.environ.get("MODEL", "Tongyi-MAI/MAI-UI-2B"))
SERVED_NAME = os.environ.get("SERVED_NAME", "MAI-UI-2B")
UNLOGGED = os.environ.get("MWT_UNLOGGED", "")

# MobileWorld containers publish their backend on 127.0.0.1:(BACKEND_BASE + i) only
# and are named "<CONTAINER_PREFIX>_<i>" (upstream MobileWorld default: mobile_world_env_0, ...).
BACKEND_BASE = int(os.environ.get("BACKEND_BASE", "16800"))
CONTAINER_PREFIX = os.environ.get("MW_CONTAINER_PREFIX", "mobile_world_env")


def env_urls(first: int, count: int) -> list:
    return [f"http://localhost:{BACKEND_BASE + i}" for i in range(first, first + count)]
