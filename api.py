"""Root entrypoint shim for `python api.py` and `import api` -> `backend/api.py`."""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_BACKEND = os.path.join(_ROOT, "backend")
_ML = os.path.join(_ROOT, "ml")
for _p in (_BACKEND, _ML, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.api import *  # noqa: F401, F403, E402
from backend.api import app, config  # noqa: F401, E402

if __name__ == "__main__":
    print(f"\nJalDrishti Maritime Vision API running at http://localhost:{config.PORT} "
          f"(profile={config.RUNTIME_PROFILE}, device={config.DEVICE})\n")
    if not config.LAZY_LOAD_MODELS:
        from backend.api import _load_model
        _load_model()
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
