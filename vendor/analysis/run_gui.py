#!/usr/bin/env python3
"""Direct launcher for the Network Analysis Engine Native Desktop GUI Suite."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from network_gui.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
