"""Pytest path bootstrap so tests import cleanly from backend/, ml/, and repo root."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, "backend")
ML = os.path.join(ROOT, "ml")
for p in (BACKEND, ML, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
