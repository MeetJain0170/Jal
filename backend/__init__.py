"""JalDrishti Backend Package — wires backend/ and ml/ onto sys.path."""
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
ML_DIR = os.path.join(ROOT_DIR, "ml")

for _p in (BACKEND_DIR, ML_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
