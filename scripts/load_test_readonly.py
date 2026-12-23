"""DeepRAG 8000 端口只读并发压测样板。

两种模式：
    python scripts/load_test_readonly.py                # 实跑 1/4/8 并发
    python scripts/load_test_readonly.py --selftest     # 本地桩服务自检，不联网

只读边界：本脚本只会请求 /health、/ready、/metrics 和 POST /query。
/query 走检索 + 生成，不写向量库、不建索引、不改配置。其他端点一概不碰。

指标口径：
    QPS      = 成功请求数 / 该档总墙钟时间（含排队）
    P50/P95  = 单请求耗时（秒）的最近秩分位
    错误率   = 非 2xx 或抛异常的请求数 / 总请求数
    资源     = 压测期间轮询 /metrics，取 CPU 与内存峰值

用法示例：
    python scripts/load_test_readonly.py --url http://127.0.0.1:8000 --endpoints query --rounds 5 3 2 --profile fast
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

READONLY_ENDPOINTS = ("health", "ready", "query")
DEFAULT_API_KEY_HEADER = "loadtest-local"


def _validate_http_url(url: str) -> str:
    """仅允许 http/https 协议，防止命令行传入 file:// 等本地协议。"""
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"不支持的 URL 协议: {url}")
    return url


def mask_secret(value: str) -> str:
    """密钥只留前 6 位和长度，日志与报告一律走这里。"""
    if not value:
        return "<empty>"
    head = value[:6] if len(value) >= 6 else value[:2]
    return f"{head}...(len={len(value)})"


def percentile(values: Sequence[float], q: float) -> float:
    """最近秩法分位，q 取 0~100；空样本返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def http_call(
    url: str,
    method: str = "GET",
    payload: Optional[dict] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 60.0,
) -> Tuple[int, float, str]:
    """返回 (状态码, 耗时秒, 错误信息)；网络异常状态码记 0。"""
    body = None
    hdrs = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)

    _validate_http_url(url)
    started = time.perf_counter()
    try:
        req = urllib.request.Request(
            url, data=body, headers=hdrs, method=method
        )  # noqa: S310
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            resp.read()
            return resp.status, time.perf_counter() - started, ""
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        except (OSError, ValueError) as read_exc:
            print(
                f"[load_test_readonly] drain HTTPError body failed: {read_exc}",
                file=sys.stderr,
            )
        return exc.code, time.perf_counter() - started, f"HTTP {exc.code}"
    except Exception as exc:
        return 0, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"


def build_request(
    base_url: str,
    endpoint: str,
    args: argparse.Namespace,
    question: Optional[str] = None,
) -> Tuple[str, str, Optional[dict], Dict[str, str]]:
    """把端点名翻译成 (url, method, payload, headers)。"""
    base = base_url.rstrip("/")
    headers: Dict[str, str] = {}
    if endpoint == "query":
        payload = {
            "question": question or args.question,
            "collection_name": args.collection,
            "profile": args.profile,
            "max_retries": args.max_retries,
        }
        headers["X-API-Key"] = args.api_key_header
        return f"{base}/query", "POST", payload, headers
    return f"{base}/{endpoint}", "GET", None, headers


def one_stage(
    base_url: str,
    endpoint: str,
    concurrency: int,
    rounds: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """闭式负载：concurrency 个线程，每线程发 rounds 次。"""
    qpool = getattr(args, "question_pool", None) or [args.question]
    latencies: List[float] = []
    errors: List[str] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        for i in range(rounds):
            question = None
            if endpoint == "query" and len(qpool) > 1:
                question = qpool[(idx * rounds + i) % len(qpool)]
            url, method, payload, headers = build_request(
                base_url, endpoint, args, question
            )
            status, elapsed, err = http_call(
                url, method, payload, headers, args.timeout
            )
            ok = 200 <= status < 300
            with lock:
                latencies.append(elapsed)
                if not ok:
                    errors.append(f"status={status} {err}".strip())

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(worker, range(concurrency)))
    wall = time.perf_counter() - started

    total = concurrency * rounds
    ok_count = total - len(errors)
    buckets: Dict[str, int] = {}
    for item in errors:
        key = item.split(" ")[0]
        buckets[key] = buckets.get(key, 0) + 1

    return {
        "endpoint": endpoint,
        "concurrency": concurrency,
        "rounds": rounds,
        "total": total,
        "ok": ok_count,
        "error_count": len(errors),
        "error_rate": round(len(errors) / total, 4) if total else 0.0,
        "error_buckets": buckets,
        "wall_seconds": round(wall, 3),
        "qps": round(ok_count / wall, 2) if wall > 0 else 0.0,
        "p50": round(percentile(latencies, 50), 3),
        "p95": round(percentile(latencies, 95), 3),
        "min": round(min(latencies), 3) if latencies else 0.0,
        "max": round(max(latencies), 3) if latencies else 0.0,
        "mean": round(statistics.fmean(latencies), 3) if latencies else 0.0,
    }


class MetricsSampler:
    """压测期间每秒抓一次 /metrics，提取 CPU 与内存。"""

    def __init__(self, base_url: str, interval: float = 1.0) -> None:
        self.url = base_url.rstrip("/") + "/metrics"
        self.interval = interval
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _snapshot(self) -> None:
        try:
            _validate_http_url(self.url)
            with urllib.request.urlopen(self.url, timeout=3.0) as resp:  # noqa: S310
                text = resp.read().decode("utf-8", "replace")
        except Exception:
            return
        sample: Dict[str, Any] = {"ts": time.time()}
        for line in text.splitlines():
            if line.startswith("deeprag_cpu_usage_percent "):
                sample["cpu_percent"] = float(line.split()[-1])
            elif line.startswith("deeprag_memory_usage_bytes "):
                sample["memory_bytes"] = int(float(line.split()[-1]))
        if len(sample) > 1:
            self.samples.append(sample)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._snapshot()
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if not self.samples:
            return {"available": False, "note": "metrics 不可用或未采到样本"}
        cpu = [s["cpu_percent"] for s in self.samples if "cpu_percent" in s]
        mem = [s["memory_bytes"] for s in self.samples if "memory_bytes" in s]
        return {
            "available": True,
            "samples": len(self.samples),
            "cpu_peak_percent": round(max(cpu), 1) if cpu else None,
            "cpu_mean_percent": round(statistics.fmean(cpu), 1) if cpu else None,
            "memory_peak_mb": round(max(mem) / 1024 / 1024, 1) if mem else None,
            "memory_mean_mb": (
                round(statistics.fmean(mem) / 1024 / 1024, 1) if mem else None
            ),
        }


def print_stage(result: Dict[str, Any]) -> None:
    print(
        f"[{result['endpoint']}] 并发 {result['concurrency']:>2} x {result['rounds']} 次 | "
        f"QPS {result['qps']:>7} | P50 {result['p50']:>7}s | P95 {result['p95']:>7}s | "
        f"错误率 {result['error_rate'] * 100:>5.1f}% | 墙钟 {result['wall_seconds']}s"
    )
    if result["error_buckets"]:
        print(f"    错误分布: {result['error_buckets']}")


def print_resources(res: Dict[str, Any]) -> None:
    if not res.get("available"):
        print(f"资源报告: 不可用（{res.get('note')}）")
        return
    print(
        f"资源报告: 样本 {res['samples']} | CPU 峰值 {res['cpu_peak_percent']}% "
        f"(均值 {res['cpu_mean_percent']}%) | 内存峰值 {res['memory_peak_mb']}MB "
        f"(均值 {res['memory_mean_mb']}MB)"
    )


def selftest() -> int:
    """起本地桩服务跑完整链路，不碰 8000 端口。"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    checks: List[Tuple[str, bool, str]] = []

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def _send(
            self, code: int, body: bytes, ctype: str = "application/json"
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, b'{"status":"healthy"}')
            elif self.path == "/metrics":
                body = (
                    "deeprag_cpu_usage_percent 12.5\n"
                    "deeprag_memory_usage_bytes 104857600\n"
                ).encode()
                self._send(200, body, "text/plain")
            elif self.path == "/fail":
                self._send(500, b'{"detail":"boom"}')
            else:
                self._send(404, b'{"detail":"not found"}')

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            if self.path == "/query":
                time.sleep(0.01)
                self._send(200, b'{"answer":"stub","citations":[]}')
            else:
                self._send(404, b'{"detail":"not found"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    args = argparse.Namespace(
        question="stub question",
        collection="default",
        profile="fast",
        max_retries=0,
        api_key_header=DEFAULT_API_KEY_HEADER,
        timeout=10.0,
        question_pool=["stub question"],
    )

    try:
        for conc in (1, 4, 8):
            result = one_stage(base, "query", conc, 3, args)
            checks.append(
                (
                    f"query 并发 {conc} 计数",
                    result["total"] == conc * 3 and result["ok"] == conc * 3,
                    f"total={result['total']} ok={result['ok']}",
                )
            )
            checks.append(
                (
                    f"query 并发 {conc} 指标可用",
                    result["qps"] > 0
                    and result["p95"] > 0
                    and result["error_rate"] == 0,
                    f"qps={result['qps']} p95={result['p95']} err={result['error_rate']}",
                )
            )

        sampler = MetricsSampler(base, interval=0.2)
        sampler.start()
        time.sleep(0.6)
        res = sampler.stop()
        checks.append(
            (
                "资源采样可解析",
                bool(res.get("available"))
                and res.get("cpu_peak_percent") == 12.5
                and res.get("memory_peak_mb") == 100.0,
                json.dumps(res, ensure_ascii=False),
            )
        )

        bad = one_stage(base, "fail", 2, 3, args)
        checks.append(
            (
                "错误路径统计",
                bad["error_rate"] == 1.0 and bad["ok"] == 0,
                f"err={bad['error_rate']} ok={bad['ok']}",
            )
        )

        checks.append(
            (
                "密钥掩码不含明文",
                mask_secret("sk-abcdef123456").endswith("(len=15)")
                and "abcdef123456" not in mask_secret("sk-abcdef123456"),
                mask_secret("sk-abcdef123456"),
            )
        )
    finally:
        server.shutdown()

    passed = sum(1 for _, ok, _ in checks if ok)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} - {detail}")
    print(f"\n自检结果: {passed}/{len(checks)} 通过")
    return 0 if passed == len(checks) else 1


ENV_PROBES = {
    "SILICONFLOW_API_KEY": ("https://api.siliconflow.cn/v1/models", "GET"),
    "OPENROUTER_API_KEY": ("https://openrouter.ai/api/v1/key", "GET"),
}


def read_env_values(path: str, keys: Sequence[str]) -> Dict[str, str]:
    found: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, _, value = stripped.partition("=")
            name = name.strip()
            if name in keys:
                found[name] = value.strip().strip('"').strip("'")
    return found


def check_env_secrets(env_path: str) -> int:
    """只读探测两处密钥是否失效，全程不打印明文。"""
    keys = list(ENV_PROBES)
    values = read_env_values(env_path, keys)
    failed = 0
    for name in keys:
        value = values.get(name, "")
        if not value:
            print(f"{name}: 未在 .env 找到，跳过")
            failed += 1
            continue
        url, method = ENV_PROBES[name]
        status, elapsed, err = http_call(
            url, method, None, {"Authorization": f"Bearer {value}"}, timeout=15.0
        )
        if status in (401, 403):
            verdict = "失效"
        elif 200 <= status < 300:
            verdict = "有效"
        elif status == 429:
            verdict = "待核(限流)"
        else:
            verdict = "待核"
        print(
            f"{name}: {mask_secret(value)} -> HTTP {status} | {verdict} | {elapsed:.2f}s"
            + (f" | {err}" if err and status == 0 else "")
        )
        if verdict == "失效":
            failed += 1
    return 0 if failed == 0 else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DeepRAG 只读并发压测")
    parser.add_argument("--selftest", action="store_true", help="本地桩服务自检")
    parser.add_argument(
        "--check-env-secrets", metavar="ENV_PATH", help="只读核验 .env 密钥有效性"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--endpoints",
        nargs="+",
        default=["health", "query"],
        choices=READONLY_ENDPOINTS,
    )
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--rounds", nargs="+", type=int, default=[10, 4, 2])
    parser.add_argument("--question", default="DeepRAG 支持哪些文档格式？")
    parser.add_argument(
        "--question-file",
        default="",
        help="每行一个问题，按序轮换，避免命中服务端答案缓存",
    )
    parser.add_argument("--collection", default="default")
    parser.add_argument(
        "--profile", default="fast", choices=["fast", "balanced", "precise"]
    )
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--api-key-header", default=DEFAULT_API_KEY_HEADER)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    if args.question_file:
        with open(args.question_file, "r", encoding="utf-8") as fh:
            pool = [
                ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")
            ]
        if not pool:
            parser.error("--question-file 里没有有效问题")
        args.question_pool = pool
    else:
        args.question_pool = [args.question]

    if args.selftest:
        return selftest()
    if args.check_env_secrets:
        return check_env_secrets(args.check_env_secrets)

    if len(args.rounds) != len(args.concurrency):
        parser.error("--rounds 的数量必须与 --concurrency 对齐")

    print(
        f"目标 {args.url} | 端点 {args.endpoints} | 并发 {args.concurrency} | 只读模式"
    )
    sampler = MetricsSampler(args.url)
    sampler.start()

    report: Dict[str, Any] = {
        "target": args.url,
        "endpoints": args.endpoints,
        "concurrency": args.concurrency,
        "rounds": args.rounds,
        "stages": [],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for endpoint in args.endpoints:
        for conc, rounds in zip(args.concurrency, args.rounds):
            result = one_stage(args.url, endpoint, conc, rounds, args)
            print_stage(result)
            report["stages"].append(result)

    resources = sampler.stop()
    print_resources(resources)
    report["resources"] = resources

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"JSON 报告: {args.json_out}")

    bad = [s for s in report["stages"] if s["error_rate"] > 0]
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
