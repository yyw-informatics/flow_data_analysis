"""Make ``rareflow`` importable when running scripts without installing the package.

Each script imports this first; it puts the repo's ``src/`` directory on ``sys.path``.
(If you ``pip install -e .`` instead, this is a harmless no-op.)
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
