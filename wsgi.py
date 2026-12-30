"""WSGI production entrypoint for Gunicorn / Docker / Render / HF Spaces."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_BACKEND = os.path.join(_ROOT, "backend")
_ML = os.path.join(_ROOT, "ml")
for _p in (_BACKEND, _ML, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.api import app  # noqa: F401, E402
