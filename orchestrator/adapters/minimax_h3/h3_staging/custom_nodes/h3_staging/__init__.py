"""ComfyUI loader shim for the packaged H3 node implementation."""
from pathlib import Path
import sys

_repository_root = Path(__file__).resolve().parents[6]
if str(_repository_root) not in sys.path:
    sys.path.insert(0, str(_repository_root))

from orchestrator.adapters.minimax_h3 import h3_staging as _implementation

NODE_CLASS_MAPPINGS = _implementation.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = _implementation.NODE_DISPLAY_NAME_MAPPINGS