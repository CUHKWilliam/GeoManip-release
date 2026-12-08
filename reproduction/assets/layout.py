"""Use the repository checkout as the source for generated demo assets."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "reproduction" / "inputs"
ASSETS = ROOT / "demo" / "public" / "assets"
RELEASE = Path(os.environ.get("GEOMANIP_UPSTREAM", ROOT)).resolve()
