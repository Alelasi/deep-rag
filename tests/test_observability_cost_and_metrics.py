"""
可观测层单元测试：成本治理（预算强制）与性能监控（线程安全 / 内存有界）

覆盖 P2 对存量模块的改造点：
- CostTracker：预算硬拦截、熔断标志、按租户聚合、明细环形缓冲不影响统计
- PerformanceMonitor：并发写入不丢计数、滑动窗口有界、分位数索引不越界

纯逻辑测试，不依赖 Qdrant / LLM / 网络，本地可直接运行。
"""
import threading

import pytest

from src.observability.cost_tracker import (
    BudgetExceededError,
    CostTracker,
    TokenUsage,
)
from src.observability.tracer import PerformanceMonitor, _percentile

pytestmark = pytest.mark.L1


# ==================== 辅助 ====================

def _make_tracker(**kwargs) -> CostTracker:
    """构造独立 tracker，避免污染全局单例。"""
    return CostTracker(**kwargs)


def _track_fixed(tracker: CostTracker, cost_each: float, times: int, tenant=None):
    """绕过 token 计数，直接注入固定成本，让断言不依赖 tiktoken 是否安装。"""
    for _ in range(times):
        usage = TokenUsage(
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
            model="gpt-4",
            cost_usd=cost_each,
            timestamp=0.0,
            tenant=tenant or "default",
        )
        with tracker._lock:
            tracker.usage_records.append(usage)
            tracker.total_cost += cost_each
            tracker._total_tokens += usage.total_tokens
            tracker._total_calls += 1
            tracker._accumulate_locked(tracker._by_model, usage.model, usage)
            tracker._accumulate_locked(tracker._by_tenant, usage.tenant, usage)
            tracker._check_budget_locked()


# ==================== 预算配置校验 ====================

class TestBudgetConfig:
    def test_set_budget_rejects_non_positive(self):
        t = _make_tracker()
        with pytest.raises(ValueError):
            t.set_budget(0)
        with pytest.raises(ValueError):
            t.set_budget(-1.0)

    def test_set_budget_rejects_bad_threshold(self):
        t = _make_tracker()
        with pytest.raises(ValueError):
            t.set_budget(1.0, warning_threshold=0)
        with pytest.raises(ValueError):
            t.set_budget(1.0, warning_threshold=1.5)

    def test_enforce_defaults_off_for_backward_compat(self):
        """默认不开强制拦截，保证既有调用方行为不变。"""
        t = _make_tracker()
        t.set_budget(1.0)
        assert t.budget_enforce is False


# ==================== 预算准入检查 ====================

class TestCheckBudget:
    def test_no_budget_returns_disabled(self):
        t = _make_tracker()
        status = t.check_budget()
        assert status["enabled"] is False
        assert status["limit_usd"] is None

    def test_within_budget_passes(self):
        t = _make_tracker()
        t.set_budget(1.0, enforce=True)
        _track_fixed(t, cost_each=0.1, times=3)   # 用掉 0.3
        status = t.check_budget(estimated_cost=0.1)
        assert status["enabled"] is True
        assert status["tripped"] is False
        assert status["remaining_usd"] == pytest.approx(0.7)

    def test_enforce_raises_when_projection_exceeds(self):
        """关键行为：预估成本让总额触限时，在调用 LLM 之前就拒绝。"""
        t = _make_tracker()
        t.set_budget(1.0, enforce=True)
        _track_fixed(t, cost_each=0.3, times=3)   # 用掉 0.9
        with pytest.raises(BudgetExceededError) as exc:
            t.check_budget(estimated_cost=0.2)    # 0.9 + 0.2 >= 1.0
        assert exc.value.budget_limit == 1.0
        assert exc.value.estimated_cost == pytest.approx(0.2)

    def test_warn_only_mode_never_raises(self):
        """enforce=False 时即使超支也只告警，保持向后兼容。"""
        t = _make_tracker()
        t.set_budget(1.0, enforce=False)
        _track_fixed(t, cost_each=1.0, times=2)   # 用掉 2.0，已超支
        status = t.check_budget(estimated_cost=5.0)
        assert status["tripped"] is True
        assert status["enforce"] is False         # 不抛异常

    def test_tripped_flag_is_sticky(self):
        """一旦熔断，即便后续 estimated_cost=0 也继续拒绝。"""
        t = _make_tracker()
        t.set_budget(1.0, enforce=True)
        _track_fixed(t, cost_each=1.5, times=1)
        assert t._budget_tripped is True
        with pytest.raises(BudgetExceededError):
            t.check_budget(estimated_cost=0.0)

    def test_raising_budget_clears_trip(self):
        """人工提额视为干预，应解除熔断。"""
        t = _make_tracker()
        t.set_budget(1.0, enforce=True)
        _track_fixed(t, cost_each=1.5, times=1)
        t.set_budget(10.0, enforce=True)
        assert t._budget_tripped is False
        assert t.check_budget(estimated_cost=0.1)["tripped"] is False

    def test_negative_estimate_is_clamped(self):
        """负数预估不得用来「刷低」已用额度。"""
        t = _make_tracker()
        t.set_budget(1.0, enforce=True)
        _track_fixed(t, cost_each=0.95, times=1)
        status = t.check_budget(estimated_cost=-100.0)
        assert status["projected_usd"] == pytest.approx(0.95)


# ==================== track() 行为 ====================

class TestTrackBehaviour:
    @pytest.fixture(autouse=True)
    def _offline_tiktoken(self, monkeypatch):
        """屏蔽 tiktoken 外网拉取词表，确保纯离线确定性运行。"""
        import sys
        from types import SimpleNamespace

        ct_mod = sys.modules["src.observability.cost_tracker"]

        monkeypatch.setattr(ct_mod, "TIKTOKEN_AVAILABLE", True)
        monkeypatch.setattr(
            ct_mod,
            "tiktoken",
            SimpleNamespace(
                encoding_for_model=lambda _m: SimpleNamespace(
                    encode=lambda text: list(text)
                )
            ),
        )

    def test_track_does_not_raise_by_default(self):
        """钱已经花了，默认不抛异常丢结果，只置熔断位。"""
        t = _make_tracker()
        t.set_budget(0.0000001, enforce=True)
        usage = t.track("你好" * 50, "世界" * 50, "gpt-4")
        assert isinstance(usage, TokenUsage)
        assert t._budget_tripped is True

    def test_track_raises_when_opted_in(self):
        t = _make_tracker()
        t.set_budget(0.0000001, enforce=True)
        with pytest.raises(BudgetExceededError):
            t.track("你好" * 50, "世界" * 50, "gpt-4", raise_on_exceed=True)

    def test_track_records_tenant(self):
        t = _make_tracker()
        t.track("hi", "there", "gpt-4o-mini", tenant="acme")
        summary = t.get_summary()
        assert "acme" in summary["by_tenant"]
        assert summary["by_tenant"]["acme"]["calls"] == 1

    def test_free_local_model_costs_zero(self):
        t = _make_tracker()
        t.track("prompt", "answer", "lmstudio")
        assert t.get_summary()["total_cost"] == 0.0

    def test_pricing_lookup_prefers_most_specific_key(self):
        """回归：gpt-4 是 gpt-4o-mini 的子串、且排在定价表首位，不能被抢先命中。

        修复前逐键 `key in model` 命中即 break，导致 gpt-4-turbo / gpt-4o /
        gpt-4o-mini 全部按 gpt-4 计价 —— gpt-4o-mini 被高估 200 倍
        （输入 0.00015 → 0.03 /1K）。本测试锁住三级匹配（精确 → 正向最长 → 反向最短）。
        """
        t = _make_tracker()
        # 1K 输入 + 1K 输出，逐模型对齐 PRICING 原值
        assert t.calculate_cost(1000, 1000, "gpt-4") == pytest.approx(0.03 + 0.06)
        assert t.calculate_cost(1000, 1000, "gpt-4-turbo") == pytest.approx(0.01 + 0.03)
        assert t.calculate_cost(1000, 1000, "gpt-4o") == pytest.approx(0.005 + 0.015)
        assert t.calculate_cost(1000, 1000, "gpt-4o-mini") == pytest.approx(0.00015 + 0.0006)
        # 带日期的型号应落到最具体的那条，而不是 gpt-4
        assert t.calculate_cost(1000, 1000, "gpt-4o-mini-2024-07-18") == pytest.approx(
            0.00015 + 0.0006
        )
        # 未知模型按免费处理：不抛异常，也不能误命中任何表键
        assert t.calculate_cost(1000, 1000, "qwen2.5-7b") == 0.0


# ==================== 内存有界性 ====================

class TestBoundedMemory:
    def test_records_are_capped(self):
        t = _make_tracker(max_records=10)
        _track_fixed(t, cost_each=0.001, times=100)
        assert len(t.usage_records) == 10          # 明细被环形缓冲淘汰

    def test_aggregates_survive_eviction(self):
        """核心回归点：明细淘汰后统计值仍必须是全量的。"""
        t = _make_tracker(max_records=10)
        _track_fixed(t, cost_each=0.001, times=100)
        summary = t.get_summary()
        assert summary["total_calls"] == 100
        assert summary["total_tokens"] == 3000
        assert summary["total_cost"] == pytest.approx(0.1)
        assert summary["by_model"]["gpt-4"]["calls"] == 100

    def test_empty_summary_shape(self):
        t = _make_tracker()
        summary = t.get_summary()
        assert summary["total_calls"] == 0
        assert summary["by_model"] == {}
        assert summary["by_tenant"] == {}
        assert summary["budget"] is None

    def test_reset_clears_state_but_keeps_budget(self):
        t = _make_tracker()
        t.set_budget(5.0, enforce=True)
        _track_fixed(t, cost_each=1.0, times=3)
        t.reset()
        assert t.get_summary()["total_calls"] == 0
        assert t.budget_limit == 5.0               # 配置保留
        assert t._budget_tripped is False

    def test_summary_returns_copies(self):
        """外部改动返回值不得污染内部状态。"""
        t = _make_tracker()
        _track_fixed(t, cost_each=0.01, times=1)
        summary = t.get_summary()
        summary["by_model"]["gpt-4"]["calls"] = 999
        assert t.get_summary()["by_model"]["gpt-4"]["calls"] == 1


# ==================== 并发安全 ====================

class TestConcurrency:
    def test_cost_tracker_concurrent_writes(self):
        t = _make_tracker(max_records=50)
        threads = [
            threading.Thread(target=_track_fixed, args=(t, 0.001, 50))
            for _ in range(8)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        summary = t.get_summary()
        assert summary["total_calls"] == 400        # 8 * 50，一条不丢
        assert summary["total_cost"] == pytest.approx(0.4)

    def test_performance_monitor_concurrent_records(self):
        pm = PerformanceMonitor(window_size=100)

        def worker():
            for i in range(200):
                pm.record("node_latency", float(i))

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        stats = pm.get_stats("node_latency")
        assert stats["count"] == 1200               # 6 * 200，无锁时这里会少
        assert stats["window"] == 100               # 滑动窗口有界


# ==================== 性能监控 ====================

class TestPerformanceMonitor:
    def test_missing_metric_returns_empty(self):
        assert PerformanceMonitor().get_stats("nope") == {}

    def test_basic_stats(self):
        pm = PerformanceMonitor()
        for v in [10.0, 20.0, 30.0, 40.0]:
            pm.record("latency", v)
        stats = pm.get_stats("latency")
        assert stats["count"] == 4
        assert stats["mean"] == pytest.approx(25.0)
        assert stats["min"] == 10.0
        assert stats["max"] == 40.0
        assert stats["unit"] == "ms"

    def test_window_is_bounded_but_count_is_total(self):
        pm = PerformanceMonitor(window_size=5)
        for i in range(50):
            pm.record("m", float(i))
        stats = pm.get_stats("m")
        assert stats["count"] == 50                 # 全量计数
        assert stats["window"] == 5                 # 仅保留最近 5 个样本
        assert stats["max"] == 49.0                 # max 为全量极值

    @pytest.mark.parametrize("n", [1, 2, 3, 7, 10, 99, 100, 101])
    def test_percentiles_never_index_out_of_range(self, n):
        """原实现在特定 n 下 int(n*0.99) 可能触边，这里守住不越界。"""
        pm = PerformanceMonitor()
        for i in range(n):
            pm.record("m", float(i))
        stats = pm.get_stats("m")
        assert 0.0 <= stats["p50"] <= stats["p99"] <= float(n - 1)

    def test_percentile_helper_clamps(self):
        assert _percentile([1.0, 2.0, 3.0], 1.0) == 3.0
        assert _percentile([1.0, 2.0, 3.0], 0.0) == 1.0

    def test_snapshot_and_reset(self):
        pm = PerformanceMonitor()
        pm.record("a", 1.0)
        pm.record("b", 2.0)
        snap = pm.snapshot()
        assert set(snap.keys()) == {"a", "b"}
        pm.reset()
        assert pm.snapshot() == {}

    def test_report_does_not_crash_when_empty(self):
        assert "Performance Report" in PerformanceMonitor().report()
