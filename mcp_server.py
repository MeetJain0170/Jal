"""Root MCP server shim -> `backend/mcp_server.py`."""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_BACKEND = os.path.join(_ROOT, "backend")
_ML = os.path.join(_ROOT, "ml")
for _p in (_BACKEND, _ML, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.mcp_server import *  # noqa: F401, F403, E402

if __name__ == "__main__":
    from backend.mcp_server import main
    main()
