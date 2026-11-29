"""Root launcher for the Aerial Search & Rescue Assistant Streamlit dashboard.

Run with:
    streamlit run app.py
or directly:
    streamlit run dashboard/dashboard.py
"""

from pathlib import Path
import runpy
import sys


def main() -> None:
    """Execute the Streamlit dashboard script when launched via `streamlit run app.py`."""
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    dashboard_path = root / "dashboard" / "dashboard.py"
    runpy.run_path(str(dashboard_path), run_name="__main__")


if __name__ == "__main__":
    main()
