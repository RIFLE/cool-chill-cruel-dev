"""
Pytest configuration for this repo.

We want tests to be runnable from either:
  - LWE-benchmarking/ (recommended), or
  - LWE-benchmarking/tests/ (people often do this)

So we ensure the project root (the directory containing `src/`) is on sys.path,
making `import src...` reliable.
"""

from __future__ import annotations

import sys
from pathlib import Path


LWE_ROOT = Path(__file__).resolve().parents[1]  # .../LWE-benchmarking
if str(LWE_ROOT) not in sys.path:
    sys.path.insert(0, str(LWE_ROOT))


