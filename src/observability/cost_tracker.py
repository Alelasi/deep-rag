"""
成本控制模块

功能：
1. Token计数（精确统计）
2. 成本追踪（实时计算）
3. 预算管理（告警 + 可选的硬性拦截）
4. 成本优化建议

设计要点（生产化）：
- 默认结构化 console 输出（JSON 行），便于日志采集。
- 线程安全：token / cost 累计使用 threading.Lock 保护。
- tiktoken 为可选依赖，缺失时静默降级为估算（不崩溃）。
- **内存有界**：明细 usage_records 使用 deque(maxlen) 环形缓冲，
  聚合量（总成本/总token/按模型/按租户）用独立计数器增量维护，
  因此长期运行的 API 进程不会因明细堆积而 OOM，且统计值不会因
  明细被淘汰而失真。
- **预算强制**：set_budget(..., enforce=True) 后，check_budget()
  会在超限时抛 BudgetExceededError（熔断），供调用方在真正发起
  LLM 请求「之前」做准入判断。track() 默认仍不抛异常（钱已经花
  出去了，抛异常只会丢结果），只置熔断标志。

使用方式：
```python
from src.observability.cost_tracker import cost_tracker, track_cost

@track_cost(model="gpt-4")
def call_llm(prompt):
    return llm.invoke(prompt)

# 预算硬拦截
cost_tracker.set_budget(10.0, enforce=True)
cost_tracker.check_budget(estimated_cost=0.02)   # 超限则抛 BudgetExceededError

# 查看统计
print(cost_tracker.get_summary())
```
"""

import functools
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional

# 可选依赖：tiktoken（精确token计数）
try:
    import tiktoken

    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    tiktoken = None

log = logging.getLogger(__name__)


# ========== 结构化日志辅助 ==========


def _emit(level: int, event: str, **fields: Any) -> None:
    """以 JSON 行输出结构化日志，便于集中采集。"""
    payload: Dict[str, Any] = {"event": event}
    payload.update(fields)
    log.log(level, json.dumps(payload, ensure_ascii=False, default=str))


# ========== 1. 定价表 ==========

PRICING = {
    # OpenAI
    "gpt-4": {"input": 0.03 / 1000, "output": 0.06 / 1000},
    "gpt-4-turbo": {"input": 0.01 / 1000, "output": 0.03 / 1000},
    "gpt-4o": {"input": 0.005 / 1000, "output": 0.015 / 1000},
    "gpt-4o-mini": {"input": 0.00015 / 1000, "output": 0.0006 / 1000},
    "gpt-3.5-turbo": {"input": 0.0015 / 1000, "output": 0.002 / 1000},
    # Anthropic
    "claude-opus-4": {"input": 0.015 / 1000, "output": 0.075 / 1000},
    "claude-sonnet-4": {"input": 0.003 / 1000, "output": 0.015 / 1000},
    "claude-haiku-4": {"input": 0.0008 / 1000, "output": 0.004 / 1000},
    # 本地模型（免费）
    "ollama": {"input": 0.0, "output": 0.0},
    "lmstudio": {"input": 0.0, "output": 0.0},
    "local": {"input": 0.0, "output": 0.0},
}


# ========== 预算相关常量与异常 ==========

#: 明细记录环形缓冲默认容量。仅影响「最近 N 条明细」，不影响聚合统计。
DEFAULT_MAX_RECORDS = 5000

#: 未显式指定租户时的归属标签
_UNSCOPED_TENANT = "default"


class BudgetExceededError(RuntimeError):
    """预算超限且开启强制模式（enforce=True）时抛出。

    调用方应捕获后返回 HTTP 429/402，而不是让它冒泡成 500。
    """

    def __init__(
        self,
        message: str,
        *,
        total_cost: float,
        budget_limit: float,
        estimated_cost: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.total_cost = total_cost
        self.budget_limit = budget_limit
        self.estimated_cost = estimated_cost


def _resolve_tenant(tenant: Optional[str]) -> str:
    """解析归属租户。

    显式传入优先；否则尝试软导入多租户上下文（该模块可能不存在或
    未启用，任何异常都降级为 default，绝不能因为成本统计把主链路打挂）。
    """
    if tenant:
        return tenant
    try:
        from src.multitenant.context import get_current_tenant  # 延迟导入，避免硬耦合

        return get_current_tenant().tenant_id
    except Exception:
        return _UNSCOPED_TENANT


@dataclass
class TokenUsage:
    """Token使用记录"""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str
    cost_usd: float
    timestamp: float
    # 归属租户（多租户成本分摊用；单租户部署恒为 "default"）
    tenant: str = field(default=_UNSCOPED_TENANT)


class CostTracker:
    """成本追踪器（线程安全）"""

    def __init__(self, max_records: int = DEFAULT_MAX_RECORDS):
        # 明细：环形缓冲，容量上限固定，避免长跑进程无界增长
        self.usage_records: Deque[TokenUsage] = deque(maxlen=max_records)
        self.total_cost: float = 0.0
        self.budget_limit: Optional[float] = None
        self.budget_warning_threshold: float = 0.8  # 80%预算时告警
        self.budget_enforce: bool = False  # 是否硬拦截（默认仅告警）

        # 聚合计数器：与明细解耦，明细被淘汰也不会导致统计失真
        self._total_tokens: int = 0
        self._total_calls: int = 0
        self._by_model: Dict[str, Dict[str, Any]] = {}
        self._by_tenant: Dict[str, Dict[str, Any]] = {}
        # 熔断标志：一旦超预算置位，后续 check_budget 直接拒绝
        self._budget_tripped: bool = False

        # 线程安全锁：保护累计状态
        self._lock: threading.Lock = threading.Lock()
        # tiktoken 编码缓存（构建时也加锁保护）
        self.encodings: Dict[str, Any] = {}
        # tiktoken 运行时不可用（如下载依赖缺失）时整体降级为估算
        self._tiktoken_disabled: bool = False

        if not TIKTOKEN_AVAILABLE:
            log.warning("tiktoken 未安装，使用估算（约 1.3 token/字符，对中文近似）")

    def count_tokens(self, text: str, model: str = "gpt-4") -> int:
        """
        精确计数tokens

        Args:
            text: 文本
            model: 模型名（用于选择正确的tokenizer）

        Returns:
            token数量
        """
        if TIKTOKEN_AVAILABLE and tiktoken is not None and not self._tiktoken_disabled:
            # 编码对象构建需加锁（延迟初始化，非线程安全）
            with self._lock:
                if model not in self.encodings:
                    try:
                        self.encodings[model] = tiktoken.encoding_for_model(model)
                    except Exception:
                        # 未知模型名（如国产/免费模型）回落到通用 cl100k_base，不永久禁用进程级 tiktoken
                        try:
                            self.encodings[model] = tiktoken.get_encoding("cl100k_base")
                        except Exception:
                            # 离线且无本地编码缓存时，仅对本次加载失败置位降级
                            self.encodings[model] = None
                            self._tiktoken_disabled = True

                encoding = self.encodings[model]

            if encoding is not None:
                return len(encoding.encode(text))
            else:
                # 本模型无法使用 tiktoken，降级为估算（不崩溃）
                log.warning(f"tiktoken 编码加载失败，模型 {model} 使用估算")
                return int(len(text) * 1.3)
        else:
            # 估算（中文约1.3 token/char，英文约0.25 token/word）
            # 简化：统一按1.3计算
            return int(len(text) * 1.3)

    def calculate_cost(
        self, input_tokens: int, output_tokens: int, model: str
    ) -> float:
        """
        计算成本

        Args:
            input_tokens: 输入token数
            output_tokens: 输出token数
            model: 模型名

        Returns:
            成本（美元）
        """
        # 查找定价（三级：精确 → 正向最长子串 → 反向最短子串）
        # 为什么不能"命中即返回"：表内 "gpt-4" 是 "gpt-4o-mini" 的子串，
        # 且它在表里排第一 —— 逐键 `in` 判断会让 gpt-4o / gpt-4-turbo /
        # gpt-4o-mini 全部命中 gpt-4 的价，gpt-4o-mini 被高估 200 倍。
        # 正向取**最长**：带日期的型号（gpt-4o-mini-2024-07-18）应落到最具体的那条。
        # 反向取**最短**：模型名比表键更窄时（如 "gpt"），取最接近的表键。
        name = model.lower()
        pricing: Optional[Dict[str, float]] = PRICING.get(name)
        if pricing is None:
            forward = [k for k in PRICING if k in name]
            if forward:
                pricing = PRICING[max(forward, key=len)]
            else:
                backward = [k for k in PRICING if name in k]
                if backward:
                    pricing = PRICING[min(backward, key=len)]

        if not pricing:
            log.warning(f"未知模型定价: {model}，按免费处理")
            pricing = {"input": 0.0, "output": 0.0}

        cost = input_tokens * pricing["input"] + output_tokens * pricing["output"]

        return cost

    def track(
        self,
        input_text: str,
        output_text: str,
        model: str,
        tenant: Optional[str] = None,
        raise_on_exceed: bool = False,
    ) -> TokenUsage:
        """
        追踪一次LLM调用

        Args:
            input_text: 输入文本
            output_text: 输出文本
            model: 模型名
            tenant: 归属租户；None 时自动从多租户上下文解析，缺省 "default"
            raise_on_exceed: 记账后若已超预算是否抛 BudgetExceededError。
                默认 False —— 这次调用的钱已经花出去了，抛异常只会白白
                丢掉结果；拦截应发生在 check_budget() 的准入阶段。

        Returns:
            TokenUsage记录

        Raises:
            BudgetExceededError: 仅当 raise_on_exceed=True 且已超预算
        """
        # 计数tokens
        input_tokens = self.count_tokens(input_text, model)
        output_tokens = self.count_tokens(output_text, model)
        total_tokens = input_tokens + output_tokens

        # 计算成本
        cost = self.calculate_cost(input_tokens, output_tokens, model)
        tenant_id = _resolve_tenant(tenant)

        # 记录
        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            model=model,
            cost_usd=cost,
            timestamp=time.time(),
            tenant=tenant_id,
        )

        # 加锁保护累计状态与预算检查
        with self._lock:
            self.usage_records.append(usage)  # deque 满时自动淘汰最旧一条
            self.total_cost += cost
            self._total_tokens += total_tokens
            self._total_calls += 1
            self._accumulate_locked(self._by_model, model, usage)
            self._accumulate_locked(self._by_tenant, tenant_id, usage)

            _emit(
                logging.DEBUG,
                "cost_track",
                model=model,
                tenant=tenant_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cost_usd=cost,
                total_cost_usd=self.total_cost,
            )

            # 检查预算（锁内读取，避免重复加锁）
            self._check_budget_locked()
            exceeded = self._budget_tripped
            snapshot_cost = self.total_cost
            snapshot_limit = self.budget_limit

        if raise_on_exceed and exceeded and snapshot_limit is not None:
            raise BudgetExceededError(
                f"预算已超限：已用 ${snapshot_cost:.6f} / 限额 ${snapshot_limit:.2f}",
                total_cost=snapshot_cost,
                budget_limit=snapshot_limit,
            )

        return usage

    @staticmethod
    def _accumulate_locked(
        bucket: Dict[str, Dict[str, Any]],
        key: str,
        usage: TokenUsage,
    ) -> None:
        """把一条用量增量累加到聚合桶（调用方须已持有 self._lock）。"""
        entry = bucket.get(key)
        if entry is None:
            entry = {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }
            bucket[key] = entry

        entry["calls"] += 1
        entry["input_tokens"] += usage.input_tokens
        entry["output_tokens"] += usage.output_tokens
        entry["total_tokens"] += usage.total_tokens
        entry["cost_usd"] += usage.cost_usd

    def set_budget(
        self,
        budget_usd: float,
        warning_threshold: float = 0.8,
        enforce: bool = False,
    ) -> None:
        """
        设置预算

        Args:
            budget_usd: 预算（美元），必须 > 0
            warning_threshold: 告警阈值（0-1）
            enforce: True 时开启硬拦截 —— check_budget() 在超限时抛
                BudgetExceededError；False 时仅打日志告警（向后兼容默认值）

        Raises:
            ValueError: budget_usd <= 0 或 warning_threshold 越界
        """
        if budget_usd <= 0:
            raise ValueError(f"预算必须为正数，收到 {budget_usd}")
        if not 0 < warning_threshold <= 1:
            raise ValueError(f"告警阈值须落在 (0, 1]，收到 {warning_threshold}")

        with self._lock:
            self.budget_limit = budget_usd
            self.budget_warning_threshold = warning_threshold
            self.budget_enforce = enforce
            # 重设预算视为一次人工干预，解除既有熔断，并按新限额重判
            self._budget_tripped = False
            self._check_budget_locked()

        log.info(
            f"预算已设置: ${budget_usd:.2f} "
            f"(告警阈值 {warning_threshold*100:.0f}%, 强制拦截={enforce})"
        )

    def check_budget(self, estimated_cost: float = 0.0) -> Dict[str, Any]:
        """
        预算准入检查（**在发起 LLM 调用之前**调用）。

        Args:
            estimated_cost: 本次调用的预估成本（美元），用于预扣判断

        Returns:
            预算状态字典；未设预算时 {'enabled': False, ...}

        Raises:
            BudgetExceededError: 已开启 enforce 且（已用 + 预估）达到限额
        """
        with self._lock:
            limit = self.budget_limit
            used = self.total_cost
            enforce = self.budget_enforce
            tripped = self._budget_tripped

        if limit is None:
            return {
                "enabled": False,
                "enforce": enforce,
                "used_usd": used,
                "limit_usd": None,
                "remaining_usd": None,
                "usage_rate": None,
                "tripped": False,
            }

        projected = used + max(estimated_cost, 0.0)
        will_exceed = projected >= limit

        status = {
            "enabled": True,
            "enforce": enforce,
            "used_usd": used,
            "limit_usd": limit,
            "remaining_usd": limit - used,
            "usage_rate": used / limit,
            "projected_usd": projected,
            "tripped": tripped or will_exceed,
        }

        if enforce and (tripped or will_exceed):
            _emit(
                logging.ERROR,
                "budget_rejected",
                total_cost_usd=used,
                estimated_cost_usd=estimated_cost,
                budget_usd=limit,
            )
            raise BudgetExceededError(
                f"预算不足，请求被拒绝：已用 ${used:.6f} + 预估 "
                f"${estimated_cost:.6f} ≥ 限额 ${limit:.2f}",
                total_cost=used,
                budget_limit=limit,
                estimated_cost=estimated_cost,
            )

        return status

    def reset(self) -> None:
        """清空所有累计状态（保留预算配置）。主要供测试与运维手动归零使用。"""
        with self._lock:
            self.usage_records.clear()
            self.total_cost = 0.0
            self._total_tokens = 0
            self._total_calls = 0
            self._by_model.clear()
            self._by_tenant.clear()
            self._budget_tripped = False

    def _check_budget_locked(self) -> None:
        """检查预算（调用方须已持有 self._lock）"""
        if self.budget_limit is None:
            return

        usage_rate = self.total_cost / self.budget_limit

        if usage_rate >= 1.0:
            self._budget_tripped = True  # 置熔断位，后续 check_budget 直接拒绝
            _emit(
                logging.ERROR,
                "budget_exceeded",
                total_cost_usd=self.total_cost,
                budget_usd=self.budget_limit,
                usage_rate=usage_rate,
                enforce=self.budget_enforce,
            )
        elif usage_rate >= self.budget_warning_threshold:
            _emit(
                logging.WARNING,
                "budget_warning",
                total_cost_usd=self.total_cost,
                budget_usd=self.budget_limit,
                usage_rate=usage_rate,
            )

    def get_summary(self) -> Dict[str, Any]:
        """
        获取统计摘要

        Returns:
            {
                'total_cost': 总成本,
                'total_tokens': 总token数,
                'by_model': 按模型统计,
                'budget': 预算信息
            }
        """
        # 加锁快照聚合状态（O(模型数)，不再遍历明细，因此与环形缓冲无关）
        with self._lock:
            total_cost = self.total_cost
            total_tokens = self._total_tokens
            total_calls = self._total_calls
            budget_limit = self.budget_limit
            enforce = self.budget_enforce
            tripped = self._budget_tripped
            by_model = {k: dict(v) for k, v in self._by_model.items()}
            by_tenant = {k: dict(v) for k, v in self._by_tenant.items()}

        # 预算信息：空分支（total_calls==0）也要依据 budget_limit 构建，
        # 否则刚 set_budget、尚未 track 时 GET/POST /budget 会返回 budget=null。
        budget_info: Optional[Dict[str, Any]] = None
        if budget_limit is not None:
            budget_info = {
                "limit_usd": budget_limit,
                "used_usd": total_cost,
                "remaining_usd": budget_limit - total_cost,
                "usage_rate": total_cost / budget_limit,
                "enforce": enforce,
                "tripped": tripped,
            }

        if total_calls == 0:
            return {
                "total_cost": 0.0,
                "total_tokens": 0,
                "total_calls": 0,
                "by_model": {},
                "by_tenant": {},
                "budget": budget_info,
            }

        return {
            "total_cost": total_cost,
            "total_tokens": total_tokens,
            "total_calls": total_calls,
            "by_model": by_model,
            "by_tenant": by_tenant,
            "budget": budget_info,
        }

    def print_summary(self) -> None:
        """打印统计摘要"""
        summary = self.get_summary()

        print("\n" + "=" * 60)
        print("成本统计摘要")
        print("=" * 60)

        print(f"\n总调用次数: {summary['total_calls']}")
        print(f"总Tokens: {summary['total_tokens']:,}")
        print(f"总成本: ${summary['total_cost']:.6f}")

        if summary["budget"]:
            budget = summary["budget"]
            print("\n预算:")
            print(f"  限额: ${budget['limit_usd']:.2f}")
            print(
                f"  已用: ${budget['used_usd']:.6f} ({budget['usage_rate']*100:.1f}%)"
            )
            print(f"  剩余: ${budget['remaining_usd']:.6f}")

        if summary["by_model"]:
            print("\n按模型统计:")
            for model, stats in summary["by_model"].items():
                print(f"  {model}:")
                print(f"    调用: {stats['calls']}次")
                print(
                    f"    Tokens: {stats['total_tokens']:,} "
                    f"(输入:{stats['input_tokens']:,}, 输出:{stats['output_tokens']:,})"
                )
                print(f"    成本: ${stats['cost_usd']:.6f}")

        print("=" * 60)


# ========== 2. 全局实例 ==========

cost_tracker = CostTracker()


# ========== 3. 装饰器 ==========


def track_cost(model: str = "gpt-4") -> Callable:
    """
    装饰器：自动追踪成本

    使用方式：
    ```python
    @track_cost(model="gpt-4")
    def call_llm(prompt):
        response = llm.invoke(prompt)
        return response.content
    ```
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 执行函数
            result = func(*args, **kwargs)

            # 尝试提取输入输出
            # （需要函数返回包含input/output的对象）
            if hasattr(result, "content"):
                # LangChain AIMessage
                input_text = args[0] if args else ""
                output_text = result.content
                cost_tracker.track(input_text, output_text, model)

            return result

        return wrapper

    return decorator


# ========== 4. 使用示例 ==========

if __name__ == "__main__":
    # 示例1：手动追踪
    tracker = CostTracker()
    tracker.set_budget(1.0)  # $1预算

    # 模拟10次调用
    for _i in range(10):
        tracker.track(
            input_text="如何配置LangChain的API Key？",
            output_text="配置 LangChain 的 API Key 步骤：1. 创建.env文件..." * 20,
            model="gpt-4",
        )

    tracker.print_summary()

    # 示例2：对比不同模型成本
    print("\n对比不同模型:")
    models = ["gpt-4", "gpt-4o-mini", "claude-sonnet-4", "lmstudio"]
    input_text = "什么是RAG？" * 10
    output_text = "RAG是检索增强生成..." * 50

    for model in models:
        cost = tracker.calculate_cost(
            tracker.count_tokens(input_text, model),
            tracker.count_tokens(output_text, model),
            model,
        )
        print(f"  {model:20s}: ${cost:.6f}")
