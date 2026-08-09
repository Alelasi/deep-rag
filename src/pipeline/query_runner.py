"""子进程查询执行器 — 在隔离进程里跑 RAG 管线，避免查询崩溃/异常拖垮 Streamlit 主进程。

用法（由 app.py 以子进程方式调用）：
    python -m src.pipeline.query_runner --req <json-file>

stdin/stdout 协议（每行一条 JSON）：
    {"type": "token", "content": "..."}           # 流式 token
    {"type": "metadata", "state": {...}}          # 最终完整 state
    {"type": "error", "message": "..."}           # 执行期异常（仍体面收尾）

父进程读取 stdout 逐行解析即可获得与 stream_query 等价的产出；
若子进程异常退出（segfault / os._exit / 超时），父进程按“崩溃”处理并降级。
"""
import argparse
import io
import json
import os
import sys
import traceback

# 项目根
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---- 与 app.py 一致的运行时防护：重定向 TMPDIR，规避第三方软件劫持 ----
_APP_ROOT = ROOT
try:
    _clean = os.path.join(_APP_ROOT, "temp", "runtime_tmp")
    os.makedirs(_clean, exist_ok=True)
    # 探针只写不删：删除会触发部分环境的文件守卫 / 杀软钩子（实测可卡住进程）
    _probe = os.path.join(_clean, ".write_test")
    with open(_probe, "w", encoding="utf-8") as _f:
        _f.write("ok")
    os.environ["TMPDIR"] = _clean
    os.environ["TEMP"] = _clean
    os.environ["TMP"] = _clean
    import tempfile as _tf
    _tf.tempdir = None
except Exception:
    pass

import tempfile  # noqa: E402


def _load_env():
    p = os.path.join(_APP_ROOT, ".env")
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--req", required=True, help="JSON 请求文件路径")
    args = parser.parse_args()

    _load_env()

    try:
        with open(args.req, "r", encoding="utf-8") as f:
            req = json.load(f)
    except Exception as e:
        print(json.dumps({"type": "error", "message": f"req parse error: {e}"}))
        sys.stdout.flush()
        return

    question = req.get("question", "")
    collection_name = req.get("collection_name", "default")
    mode = req.get("mode") or None
    max_retries = int(req.get("max_retries", 2))
    dialog_turns = req.get("dialog_turns") or None
    stream = bool(req.get("stream", True))

    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", write_through=True)

    def emit(obj):
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()

    try:
        if stream:
            from src.graph import stream_query
            for chunk in stream_query(
                question,
                collection_name=collection_name,
                max_retries=max_retries,
                mode=mode,
                dialog_turns=dialog_turns,
            ):
                if chunk.get("type") == "token":
                    emit({"type": "token", "content": chunk.get("content", "")})
                elif chunk.get("type") == "metadata":
                    emit({"type": "metadata", "state": chunk.get("state", {})})
        else:
            from src.graph import rag_query
            result = rag_query(
                question,
                collection_name=collection_name,
                max_retries=max_retries,
                mode=mode,
                dialog_turns=dialog_turns,
            )
            emit({"type": "metadata", "state": result})
    except Exception as e:
        emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        # 仍把 traceback 打到 stderr 便于排查
        sys.stderr.write(traceback.format_exc())


if __name__ == "__main__":
    main()
