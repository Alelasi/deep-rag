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


def _load_env():
    """把项目根目录 .env 里的键值对读进环境变量（极简实现，不依赖 python-dotenv）。

    只用 setdefault 而**不覆盖**已存在的环境变量：子进程继承来的环境优先级
    高于 .env 文件，这样父进程显式设置的变量不会被文件里的旧值顶掉。

    解析规则：跳过空行与 # 注释行，按第一个 = 切分（值里含 = 也不会切错），
    并剥掉值两侧的引号。任何异常静默忽略——.env 读不到时应当退化到
    "用继承的环境变量"，而不是让查询进程起不来。
    """
    p = os.path.join(_APP_ROOT, ".env")
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except OSError as exc:
        print(f"[query_runner] skip .env load ({p}): {exc}", file=sys.stderr)


def main():
    """子进程入口：读请求文件 → 跑管线 → 逐行 JSON 写 stdout。

    为什么用**文件**传请求而不是命令行参数：question 可能是任意长文本，
    走 argv 会碰到 Windows 命令行长度上限（约 32K）且需要处理转义。
    写进临时文件再传路径，绕开这两个问题。

    请求参数解析失败/查询异常时，都通过 stdout 发一条 {"type": "error"} 而不是
    非零退出——父进程按协议读行即可知道失败原因，不用去猜退出码含义。
    异常同时把 traceback 写到 stderr，方便脱离父进程单独调试。
    """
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

    # 包一层 TextIOWrapper 强制 UTF-8 + write_through：
    # Windows 上 stdout 默认编码可能是 GBK，中文答案会直接抛 UnicodeEncodeError；
    # write_through=True 关掉行缓冲，保证每条消息立刻送达父进程
    # （否则流式输出会被缓冲成一大块，前端看起来像"卡住后突然全部出现"）。
    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", write_through=True)

    def emit(obj):
        """按行输出一条 JSON 消息并立即刷新。

        ensure_ascii=False 让中文保持可读（而非 \\uXXXX 转义），
        便于直接看日志排查；每行一个 JSON 对象构成行分隔协议（NDJSON）。
        """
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
            from src.graph import query as rag_query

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
