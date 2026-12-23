"""Put the standalone repo root and workers/ on sys.path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MWT_DIR = ROOT
sys.path[:0] = [str(ROOT), str(ROOT / "workers")]
