"""Superseded by scripts/build_paper_assets.py, which builds every figure, table and number.

Kept so older instructions still work:
    python scripts/make_figures.py [--pilot]  ->  runs build_paper_assets.py with the same flags
"""
import subprocess
import sys
from pathlib import Path

script = Path(__file__).resolve().parent / "build_paper_assets.py"
extra = ["--allow-incomplete"] if "--pilot" in sys.argv else []
sys.exit(subprocess.call([sys.executable, str(script), *sys.argv[1:], *extra]))
