"""根入口：uvicorn api:app --host 0.0.0.0 --port 8000

转发至 scripts.api，避免文档与测试 import 路径分裂。
"""
import logging
import os

from src.logging_config import configure_logging

# 入口处统一配置日志（幂等），必须在导入下游模块之前调用，
# 这样下游模块内残留的 logging.basicConfig 会因 root 已有 handler 而自动失效。
configure_logging(getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO))

# 启动自检：默认必须走 GPU，检测不到 CUDA 直接拒绝启动（DEEP_RAG_ALLOW_CPU=1 可显式放行）
from src.config import assert_gpu_ready  # noqa: E402

assert_gpu_ready("api")

from scripts.api import app  # noqa: E402  (需在日志配置之后导入)

__all__ = ["app"]
