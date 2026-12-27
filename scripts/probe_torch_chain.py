"""探针：找出启动期是谁间接 import torch。"""

import os

os.environ["EMBEDDING_BACKEND"] = "http"
os.environ["DEEP_RAG_ALLOW_CPU"] = "1"
import builtins
import traceback

_orig = builtins.__import__
_logged = False


def _hook(name, *a, **kw):
    global _logged
    if name == "torch" and not _logged:
        _logged = True
        print("=== TORCH IMPORT CHAIN ===", flush=True)
        traceback.print_stack(limit=80)
    return _orig(name, *a, **kw)


builtins.__import__ = _hook
import api  # noqa: E402, F401 - intentional import-chain probe

print("=== IMPORT DONE ===", flush=True)
