"""Run the TwinHeal-FedRL evaluation suite from a versioned JSON configuration."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "default.json"
cmd = [sys.executable, str(ROOT / "src" / "twinheal_refinement_experiment.py"),
       "--config", str(CONFIG), "--out", str(ROOT / "results")]
raise SystemExit(subprocess.call(cmd, cwd=ROOT))
