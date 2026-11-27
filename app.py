"""
Root entrypoint for Streamlit UI Studio.
Allows running directly with: streamlit run app.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui.app import main

if __name__ == "__main__":
    main()
