"""Reproduce Sections VI and VII from the inputs distributed with the paper."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for script in ("simulations/run.py", "empirics/run.py", "empirics/check.py"):
        subprocess.run([sys.executable, root / script], check=True)
