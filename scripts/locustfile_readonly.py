# -*- coding: utf-8 -*-
"""DeepRAG 只读 Locust 压测脚本（仅限本机 127.0.0.1 或用户显式指定的只读目标）。

用法（无头冒烟，1 并发 5 秒）：
  locust -f locustfile_readonly.py --host http://127.0.0.1:8000 --headless -u 1 -r 1 -t 5s --only-summary
"""
from __future__ import annotations

from locust import HttpUser, between, task


class DeepRAGReadonlyUser(HttpUser):
    """仅打只读探针接口，不触发写入、索引或付费 LLM 调用。"""

    wait_time = between(0.2, 0.8)

    @task(3)
    def health(self) -> None:
        with self.client.get("/health", name="/health", catch_response=True) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure(f"unexpected status {resp.status_code}")

    @task(2)
    def ready(self) -> None:
        with self.client.get("/ready", name="/ready", catch_response=True) as resp:
            if resp.status_code in (200, 503):
                resp.success()
            else:
                resp.failure(f"unexpected status {resp.status_code}")

    @task(1)
    def metrics(self) -> None:
        with self.client.get("/metrics", name="/metrics", catch_response=True) as resp:
            if resp.status_code in (200, 401, 403):
                resp.success()
            else:
                resp.failure(f"unexpected status {resp.status_code}")
