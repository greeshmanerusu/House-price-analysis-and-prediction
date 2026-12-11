"""Train and report the project models. Safe to launch from any directory."""
from pathlib import Path
import runpy

TRAINER = Path(__file__).resolve().parents[1] / "complete_project.py"
if __name__ == "__main__":
    runpy.run_path(str(TRAINER), run_name="__main__")
