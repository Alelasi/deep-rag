# -*- coding: utf-8 -*-
"""DeepRAG 云端 BGE-M3 重建与部署数字菜单工具（供 cloud_reindex.bat 调用）。

为什么不在 .bat 里直接写中文或 export 命令：
1. Windows cmd.exe 按字节偏移解析 `.bat`，混写 `chcp 65001` 与 UTF-8 中文容易闪退。
2. cmd.exe 不支持 Git Bash 的 `export` 与反斜杠续行，直接在菜单里走 Python 环境变量
   传递密钥更安全（不落入命令行参数或仓库文件）。

密钥本地缓存：
- 仅保存在已 `.gitignore` 的 `temp/.cloud_reindex.env`，绝不入库；
- 菜单随时可按 `[7]` 一键清除。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
CFG_FILE = ROOT / "temp" / ".cloud_reindex.env"
REINDEX_SCRIPT = ROOT / "scripts" / "reindex_cloud_bge_m3.py"
COMMIT_SCRIPT = ROOT / "scripts" / "quick_commit_push.py"
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
DEFAULT_RENDER_URL = os.getenv("DEEP_RAG_RENDER_URL", "").strip()


def _mask(val: str) -> str:
    """脱敏显示密钥，避免截图或录屏外泄。"""
    s = (val or "").strip()
    if not s:
        return "(未设置)"
    if len(s) <= 8:
        return f"*** (len={len(s)})"
    return f"{s[:4]}...{s[-4:]} (len={len(s)})"


def _clean(val: str) -> str:
    """清理粘贴时常见的前后空格与引号。"""
    return (val or "").strip().strip('"').strip("'").strip()


_CF_ACCOUNT_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")


def _extract_cf_account_id(raw: str) -> str:
    """兼容直接粘贴 32 位 Account ID、Cloudflare API 基址或控制台浏览器地址栏 URL。"""
    s = _clean(raw)
    for pat in (
        r"/accounts/([0-9a-fA-F]{32})(?:/|$|\?)",
        r"dash\.cloudflare\.com/([0-9a-fA-F]{32})(?:/|$|\?)",
    ):
        m = re.search(pat, s)
        if m:
            return m.group(1)
    return s


def _validate_cf_account_id(acc: str) -> str:
    """校验 Cloudflare Account ID 格式（32 位十六进制），拦截误填的 API Token。"""
    s = _extract_cf_account_id(acc)
    if not s:
        return "尚未填写 Cloudflare Account ID。"
    if s.startswith(("cfut_", "cfat_")):
        return (
            "这里填成 Cloudflare API Token（cfut_/cfat_ 开头）了，"
            "Token 应填在 [4]；[3] 要填 32 位纯十六进制 Account ID"
            "（在 dash.cloudflare.com 任意页按 Ctrl+K 搜 Copy account ID）。"
        )
    if not _CF_ACCOUNT_ID_RE.match(s):
        return f"Cloudflare Account ID 格式不对（当前长度 {len(s)}，应为 32 位 0-9/a-f 十六进制字符串）。"
    return ""


def _load_cfg() -> Dict[str, str]:
    """读取本机 temp/.cloud_reindex.env（JSON 格式防转义出错）。"""
    if CFG_FILE.is_file():
        try:
            data = json.loads(CFG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return {}


def _save_cfg(cfg: Dict[str, str]) -> None:
    CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CFG_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, CFG_FILE)
    try:
        os.chmod(CFG_FILE, 0o600)
    except OSError:
        pass


def _load_local_env_openrouter() -> str:
    """尝试读取本机 .env 里的 OPENROUTER_API_KEY（仅作默认参考，不打印全文）。"""
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return ""
    for line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("OPENROUTER_API_KEY="):
            return _clean(s.split("=", 1)[1])
    return ""


_BACK_SENTINEL = object()


def _prompt_with_default(
    label: str,
    current: str,
    *,
    secret: bool = False,
    allow_back: bool = False,
):
    hint = _mask(current) if secret else (current or "(空)")
    tip = (
        "回车保留，输入 < 回退上一项，输入 q 取消"
        if allow_back
        else "回车保留，输入 q 取消"
    )
    try:
        raw = input(f"{label} [当前: {hint}，{tip}]: ")
    except EOFError:
        return current
    cleaned = _clean(raw)
    if allow_back and cleaned in ("<", "b", "B", "back"):
        return _BACK_SENTINEL
    if cleaned.lower() in ("q", "quit"):
        return _BACK_SENTINEL if not allow_back else "__CANCEL__"
    return cleaned if cleaned else current


def _apply_field(cfg: Dict[str, str], key: str, raw_val: str) -> bool:
    """写入单项配置；格式非法时打印原因并返回 False，避免误存错字段。"""
    if key == "CF_ACCOUNT_ID":
        val = _extract_cf_account_id(raw_val)
        err = _validate_cf_account_id(val)
        if err:
            print(f"  [拦截] {err}")
            return False
        cfg[key] = val
        return True
    if key == "QDRANT_CLOUD_KEY" and raw_val.startswith(("cfut_", "cfat_")):
        print(
            "  [拦截] 这里误填成 Cloudflare API Token（cfut_/cfat_ 开头）了，"
            "Token 应填在 [4]；[2] 要填 Qdrant Cloud 控制台生成的 API Key。"
        )
        return False
    cfg[key] = raw_val
    return True


def _configure_fields(cfg: Dict[str, str]) -> list[tuple[str, str, str, bool]]:
    """返回可编辑配置项：(配置键, 显示名, 默认回退值, 是否密钥)。"""
    or_default = cfg.get("OPENROUTER_API_KEY") or _load_local_env_openrouter()
    return [
        (
            "QDRANT_CLOUD_URL",
            "Qdrant Cloud URL",
            cfg.get("QDRANT_CLOUD_URL") or DEFAULT_QDRANT_URL,
            False,
        ),
        (
            "QDRANT_CLOUD_KEY",
            "Qdrant Cloud API Key",
            cfg.get("QDRANT_CLOUD_KEY", ""),
            True,
        ),
        (
            "CF_ACCOUNT_ID",
            "Cloudflare Account ID（选 [3] 时必填）",
            cfg.get("CF_ACCOUNT_ID", ""),
            False,
        ),
        (
            "CF_API_TOKEN",
            "Cloudflare Workers AI Token（选 [3] 时必填）",
            cfg.get("CF_API_TOKEN", ""),
            True,
        ),
        ("OPENROUTER_API_KEY", "OpenRouter API Key（选 [4] 时使用）", or_default, True),
        (
            "SOURCE_COLLECTION",
            "源集合名",
            cfg.get("SOURCE_COLLECTION") or "general_kb",
            False,
        ),
        (
            "TARGET_COLLECTION",
            "目标新集合名",
            cfg.get("TARGET_COLLECTION") or "general_kb_m3",
            False,
        ),
    ]


def _configure(cfg: Dict[str, str]) -> Dict[str, str]:
    """配置子菜单：支持按编号单改任意项，也支持 [a] 逐项向导（输入 < 回退上一项）。"""
    while True:
        fields = _configure_fields(cfg)
        print("\n--- 配置参数（改完自动保存至 temp/.cloud_reindex.env，不会入库）---")
        for idx, (_key, label, val, secret) in enumerate(fields, 1):
            shown = _mask(val) if secret else (val or "(空)")
            print(f"  [{idx}] {label}: {shown}")
        print("  [a] 顺序逐项填写（输入 < 或 b 可回退上一项）")
        print("  [0] 返回主菜单（直接回车也可）")
        try:
            pick = input("请输入要修改的编号: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return cfg

        if pick in ("", "0", "q", "b"):
            return cfg

        if pick == "a":
            i = 0
            draft = dict(cfg)
            cancelled = False
            while i < len(fields):
                key, label, _val, secret = fields[i]
                cur = draft.get(key, "") or (
                    DEFAULT_QDRANT_URL
                    if key == "QDRANT_CLOUD_URL"
                    else (
                        _load_local_env_openrouter()
                        if key == "OPENROUTER_API_KEY"
                        else (
                            "general_kb"
                            if key == "SOURCE_COLLECTION"
                            else "general_kb_m3" if key == "TARGET_COLLECTION" else ""
                        )
                    )
                )
                res = _prompt_with_default(
                    f"{i + 1}) {label}", cur, secret=secret, allow_back=True
                )
                if res is _BACK_SENTINEL:
                    if i == 0:
                        print("  已经在第 1 项了。")
                    else:
                        i -= 1
                        print(f"  <- 回退到第 {i + 1} 项")
                    continue
                if res == "__CANCEL__":
                    cancelled = True
                    break
                if not _apply_field(draft, key, str(res)):
                    continue
                i += 1
            if cancelled:
                print("\n[已取消] 未保存本轮向导改动。")
            else:
                cfg.update(draft)
                _save_cfg(cfg)
                print(f"\n[已保存] {CFG_FILE}（已受 .gitignore 保护，不会入库）")
            continue

        if pick.isdigit() and 1 <= int(pick) <= len(fields):
            key, label, cur, secret = fields[int(pick) - 1]
            res = _prompt_with_default(label, cur, secret=secret, allow_back=False)
            if res is _BACK_SENTINEL:
                print("  [已取消] 保留原值。")
                continue
            if not _apply_field(cfg, key, str(res)):
                continue
            _save_cfg(cfg)
            shown = _mask(cfg[key]) if secret else (cfg[key] or "(空)")
            print(f"  [已更新并保存] {label} -> {shown}")
            continue

        print(f"  [无效输入] {pick!r}，请输入 1-{len(fields)}、a 或 0。")


def _show_status(cfg: Dict[str, str]) -> None:
    print("当前配置摘要（密钥已脱敏）：")
    print(f"  Qdrant URL    : {cfg.get('QDRANT_CLOUD_URL') or DEFAULT_QDRANT_URL}")
    print(f"  Qdrant Key    : {_mask(cfg.get('QDRANT_CLOUD_KEY', ''))}")
    print(f"  CF Account ID : {cfg.get('CF_ACCOUNT_ID') or '(未设置)'}")
    print(f"  CF AI Token   : {_mask(cfg.get('CF_API_TOKEN', ''))}")
    or_key = cfg.get("OPENROUTER_API_KEY") or _load_local_env_openrouter()
    print(f"  OpenRouter Key: {_mask(or_key)}")
    print(
        f"  集合克隆方向  : {cfg.get('SOURCE_COLLECTION') or 'general_kb'} "
        f"-> {cfg.get('TARGET_COLLECTION') or 'general_kb_m3'} (1024 维)"
    )


def _run_reindex(cfg: Dict[str, str], mode: str) -> None:
    q_url = _clean(cfg.get("QDRANT_CLOUD_URL") or DEFAULT_QDRANT_URL)
    q_key = _clean(cfg.get("QDRANT_CLOUD_KEY", ""))
    src = _clean(cfg.get("SOURCE_COLLECTION") or "general_kb")
    dst = _clean(cfg.get("TARGET_COLLECTION") or "general_kb_m3")

    if not q_key:
        print("\n[提示] 尚未填写 Qdrant Cloud API Key，请先按 [1] 配置。")
        return

    env = os.environ.copy()
    env["QDRANT_CLOUD_URL"] = q_url
    env["QDRANT_CLOUD_KEY"] = q_key
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        sys.executable,
        str(REINDEX_SCRIPT),
        "--source",
        src,
        "--target",
        dst,
        "--dim",
        "1024",
        "--batch-size",
        "64",
        "--concurrency",
        "6",
        "--upsert-batch",
        "256",
    ]

    if mode == "dry":
        cmd.append("--dry-run")
        print("\n--- 开始试算（只读取统计，不调 Embedding、不写库）---")
    elif mode == "cf":
        acc = _extract_cf_account_id(cfg.get("CF_ACCOUNT_ID", ""))
        tok = _clean(cfg.get("CF_API_TOKEN", ""))
        acc_err = _validate_cf_account_id(acc)
        if acc_err:
            print(f"\n[还差一步] {acc_err}")
            print("不用回菜单了：直接去浏览器打开 https://dash.cloudflare.com")
            print("把地址栏里的整串网址（或 32 位账号 ID）复制粘贴到下面回车即可。")
            while acc_err:
                try:
                    raw = input("粘贴 Cloudflare 网址或 32 位账号 ID（直接回车取消）: ")
                except (EOFError, KeyboardInterrupt):
                    return
                if not _clean(raw):
                    print("已取消，返回主菜单。")
                    return
                cand = _extract_cf_account_id(raw)
                acc_err = _validate_cf_account_id(cand)
                if acc_err:
                    print(f"  [仍不对] {acc_err}")
                    continue
                acc = cand
                cfg["CF_ACCOUNT_ID"] = acc
                _save_cfg(cfg)
                print(f"  [已保存账号 ID] {acc}，继续启动建库...\n")
        if not tok:
            print(
                "\n[已拦截 · 未启动建库] 请先按 [1] -> [4] 填写 Cloudflare Workers AI Token。"
            )
            try:
                input("\n按回车返回主菜单...")
            except EOFError:
                pass
            return
        env["EMBEDDING_API_KEY"] = tok
        api_base = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1"
        cmd.extend(["--api-base", api_base, "--model", "@cf/baai/bge-m3"])
        print(f"\n--- 开始写入 {dst}（Cloudflare Workers AI @cf/baai/bge-m3）---")
        print("（支持断点续跑：中断后重按 [3] 会自动跳过已完成条目）")
    elif mode == "or":
        key = _clean(cfg.get("OPENROUTER_API_KEY") or _load_local_env_openrouter())
        if not key:
            print("\n[提示] 请先按 [1] 填写 OpenRouter API Key。")
            return
        env["EMBEDDING_API_KEY"] = key
        cmd.extend(
            ["--api-base", "https://openrouter.ai/api/v1", "--model", "baai/bge-m3"]
        )
        print(f"\n--- 开始写入 {dst}（OpenRouter baai/bge-m3）---")
        print(
            "（提醒：请先确认 OpenRouter Key 限额/余额 >= $0.05，否则会半路报 402/403）"
        )

    rc = subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=3600).returncode
    print(f"\n[执行结束] 退出码={rc}")
    try:
        input("\n按回车返回主菜单...")
    except EOFError:
        pass


def _check_render() -> None:
    cfg = _load_cfg()
    base = _clean(cfg.get("RENDER_URL") or DEFAULT_RENDER_URL).rstrip("/")
    if not base:
        print(
            "\n--- 探测 Render 线上状态：未设置 DEEP_RAG_RENDER_URL 或本地 RENDER_URL，跳过 ---"
        )
        return
    print(f"\n--- 探测 Render 线上状态：{base} ---")
    for path in ("/health", "/version", "/ready"):
        url = f"{base}{path}"
        if not url.startswith(("https://", "http://")):
            print(f"  {path} -> 跳过: 非法 URL 协议")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "DeepRAG-Check/1.0"})
        try:
            # base 经上面 http/https 白名单校验，仅用于只读健康探测
            with urllib.request.urlopen(req, timeout=20) as resp:  # nosec B310
                body = resp.read().decode("utf-8", errors="replace")
                print(f"  {path} -> HTTP {resp.status} | {body[:220]}")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            print(f"  {path} -> HTTP {e.code} | {body[:220]}")
        except Exception as e:
            print(f"  {path} -> 失败: {type(e).__name__}: {e}")


def _run_commit_push() -> None:
    print("\n--- 启动一键中文提交与直推工具 ---")
    subprocess.run([sys.executable, str(COMMIT_SCRIPT)], cwd=str(ROOT), timeout=600)


def _clear_cfg() -> Dict[str, str]:
    if CFG_FILE.is_file():
        CFG_FILE.unlink()
        print(f"\n[已清除] 删除 {CFG_FILE}")
    else:
        print("\n[提示] 本地无缓存凭证文件。")
    return {}


def main() -> int:
    os.chdir(ROOT)
    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8", errors="replace")
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "chcp 65001 >nul"], check=False, timeout=10)

    cfg = _load_cfg()
    while True:
        print("\n" + "=" * 64)
        print("  DeepRAG 云端 BGE-M3 建库与部署控制台")
        print("=" * 64)
        _show_status(cfg)
        print("-" * 64)
        print("  [1] 配置或修改云端密钥与集合名（仅存本机 temp/，不入库）")
        print("  [2] 试算源集合总量与 Token（--dry-run，不写库）")
        print("  [3] 正式重建：Cloudflare Workers AI @cf/baai/bge-m3（免费推荐）")
        print("  [4] 正式重建：OpenRouter baai/bge-m3（需余额 >= $0.05）")
        print("  [5] 探测 Render 线上状态（/health /version /ready）")
        print("  [6] 一键提交并推送代码到 GitHub（调用 quick_commit_push）")
        print("  [7] 清除本机缓存的云端密钥")
        print("  [0] 退出")
        print("-" * 64)

        try:
            choice = input("请输入数字并回车: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0

        if choice == "1":
            cfg = _configure(cfg)
        elif choice == "2":
            _run_reindex(cfg, "dry")
        elif choice == "3":
            _run_reindex(cfg, "cf")
        elif choice == "4":
            _run_reindex(cfg, "or")
        elif choice == "5":
            _check_render()
        elif choice == "6":
            _run_commit_push()
        elif choice == "7":
            cfg = _clear_cfg()
        elif choice == "0":
            print("已退出。")
            return 0
        else:
            print(f"[无效选项] {choice!r}，请输入 0-7。")


if __name__ == "__main__":
    raise SystemExit(main())
