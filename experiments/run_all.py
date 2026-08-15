"""Run the current TwinHeal-FedRL nominal, robustness, and forecast-sensitivity experiments.

The experiment protocol is documented in configs/default.json. The executable
implementation currently uses those same values in src/twinheal_refinement_experiment.py.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
cmd = [sys.executable, str(ROOT / "src" / "twinheal_refinement_experiment.py"), "--out", str(ROOT / "results")]
raise SystemExit(subprocess.call(cmd, cwd=ROOT))
