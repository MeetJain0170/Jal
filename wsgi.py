"""WSGI production entrypoint for Gunicorn / Docker / Render / HF Spaces.
Loads root `api.py` explicitly.
"""
from __future__ import annotations

import importlib.util
import os

_API_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api.py")
_SPEC = importlib.util.spec_from_file_location("jaldrishti_api", _API_PATH)
assert _SPEC and _SPEC.loader, f"Unable to load {_API_PATH}"
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

app = _MODULE.app
