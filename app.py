from pathlib import Path
import runpy


dashboard_app = Path(__file__).resolve().parent / "dashboard" / "app.py"
runpy.run_path(str(dashboard_app), run_name="__main__")
