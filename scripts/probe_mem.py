"""探针：测量关键依赖导入后的进程私有内存增量（Windows WorkingSet/Private）。"""

import ctypes


class PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def mem():
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    h = ctypes.windll.kernel32.OpenProcess(
        0x1000 | 0x0400 | 0x0010, False, ctypes.windll.kernel32.GetCurrentProcessId()
    )
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
    ctypes.windll.kernel32.CloseHandle(h)
    if not ok:
        return 0.0, 0.0
    return c.WorkingSetSize / 1048576, c.PagefileUsage / 1048576


def show(label):
    ws, pf = mem()
    print(f"{label:<40} WS={ws:8.1f}MB PRIVATE={pf:8.1f}MB", flush=True)


show("baseline")
import torch  # noqa: F401 - intentional memory baseline probe

show("after torch")
from sentence_transformers import SentenceTransformer

show("after sentence_transformers")
m = SentenceTransformer(
    "D:/文档/ai提问相关/工作/deep-rag/models/bge-base-zh-v1.5", device="cpu"
)
show("after bge-base-zh CPU")
m = SentenceTransformer(
    "D:/文档/ai提问相关/工作/deep-rag/models/bge-base-zh-v1.5", device="cuda"
)
show("after bge-base-zh CUDA")
