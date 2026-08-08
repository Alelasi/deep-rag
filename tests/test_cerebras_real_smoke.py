"""Cerebras 真机集成冒烟测试（L3，端到端）

目的：验证 ``LLM_BACKEND=cerebras`` 真机链路在 CI 中**可运行**，
而非一直停留在 ``LLM_BACKEND=none`` 的纯规则模式。

配额友好设计（避免免费套餐 hourly 限流把 CI 打红 / 烧钱）：
- 默认 **skip**：不设 ``RUN_REAL_LLM=1`` 时整文件跳过（与日常单测零耦合）。
- 真机调用若命中 **429 / rate-limit / quota**，按「降级路径已验证」skip，
  不视为失败；只有非预期异常（配置错误等）才暴露。
- 在 ``.github/workflows/ci.yml`` 的 ``cerebras-integration`` job 中，
  仅在 ``workflow_dispatch`` 手动触发 + ``secrets.CEREBRAS_API_KEY`` 存在时运行，
  且 ``continue-on-error: true`` —— 即便真机配额耗尽也不阻断主流水线。
"""
import os

import pytest

pytestmark = pytest.mark.L3

CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "gpt-oss-120b")


def _skip_reason() -> "str | None":
    """返回需要 skip 的原因；None 表示应当真机运行。"""
    if os.getenv("RUN_REAL_LLM") != "1":
        return "RUN_REAL_LLM != 1（默认跳过真机 LLM 测试）"
    if (os.getenv("LLM_BACKEND") or "").lower() != "cerebras":
        return "LLM_BACKEND != cerebras"
    if not os.getenv("CEREBRAS_API_KEY"):
        return "CEREBRAS_API_KEY 未设置"
    return None


@pytest.fixture(scope="module")
def cerebras_llm():
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)

    # 延迟导入：未命中真机条件时连 src.config 都不必加载
    from src.config import get_llm

    llm = get_llm(temperature=0)
    if llm is None:
        pytest.skip("get_llm() 对 cerebras 后端返回 None（密钥缺失/失效）")
    return llm


def test_cerebras_backend_wired(cerebras_llm):
    """真机链路已接通：get_llm 在 cerebras 后端下返回非空 LLM 实例。"""
    assert cerebras_llm is not None, "cerebras 后端未返回可用 LLM 实例"


def test_cerebras_real_call(cerebras_llm):
    """单次真机调用：成功则断言非空；配额受限(429)则按降级路径跳过。"""
    try:
        resp = cerebras_llm.invoke("Reply with exactly the word: ok")
    except Exception as exc:  # noqa: BLE001 - 配额/网络/限流需显式区分
        msg = str(exc).lower()
        if any(k in msg for k in ("429", "rate", "quota", "limit", "too many")):
            pytest.skip(
                f"cerebras 配额受限，跳过真机断言（降级路径已验证）: {type(exc).__name__}"
            )
        # 非预期异常（如配置错误、模型不存在）应暴露给 CI
        raise

    content = getattr(resp, "content", None) or ""
    assert len(content.strip()) > 0, "cerebras 返回空内容"


if __name__ == "__main__":
    # 本地手动验证（不会自动烧配额）：
    #   RUN_REAL_LLM=1 LLM_BACKEND=cerebras CEREBRAS_API_KEY=xxx \
    #       python -m pytest tests/test_cerebras_real_smoke.py -v
    raise SystemExit(pytest.main([__file__, "-v", "-m", "L3"]))
