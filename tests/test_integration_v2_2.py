"""
集成测试 - v2.2增强检索模块
测试3种检索模式：enhanced / agentic / hybrid
"""
import pytest

pytestmark = pytest.mark.L2
import os
from unittest.mock import Mock, patch
from src.graph import query, get_enhanced_retriever


class TestEnhancedRetrievalIntegration:
    """测试增强检索模块集成到主Pipeline

    ⚠️ 2026-09-20 重写说明（原 2 个用例**恒为失败**，已查明原因）
    ------------------------------------------------------------------
    失败不是环境问题（不需要向量库/LLM 也会失败），是两个断言的目标
    已经从代码里消失了：

      · `current_step == 'query_rejected'`
        该取值在 `src/` 中 **grep 零命中** —— 断言恒假。
      · `'Enhanced v2.2' in history`
        该字符串在 `src/` 中**只出现在一个 fallback 警告分支**
        （`build.py` 的 "Hybrid modules not available"），
        断言实际打在一个**降级路径**上。

    两个技术根因：

      1. **入口加了四道前置闸门**（见 `src/pipeline/run.py` 顶部说明）。
         闲聊/常识类问题在**任何检索器之前**就被 needs_rag 短路，
         所以用例 mock 的检索器根本没被走到——它们在测一条已被截断的路径。
      2. **patch 目标失效**：`src/pipeline/run.py` 是**直接从
         `src.pipeline.caches` import** `get_enhanced_retriever` 的
         （run.py:50），而用例 patch 的是 `src.graph.get_enhanced_retriever`——
         `src/graph.py` 只是薄转发层，patch 的这个名字没人读，**完全无效**。

    原始意图（"闲聊不应被当作知识问题处理"）作为产品行为**仍然成立**，
    只是实现层从 enhanced 检索器搬到了 needs_rag 闸门。因此重写为
    **直接断言闸门行为**：纯函数、零外部依赖、可在任何环境运行。

    真要做端到端验证，请看本文件末尾标了 skip 的用例（需真实向量库+LLM）。
    """

    def test_chitchat_query_short_circuited_by_gate(self):
        """闲聊查询：由 needs_rag 前置闸门短路，不进入任何检索器。

        （原 test_enhanced_mode_invalid_query 的等价重写，见类文档说明）
        """
        from src.agents.query_analyzer import needs_rag

        for q in ("你好", "在吗"):
            rag_needed, reason = needs_rag(q)
            assert rag_needed is False, f"{q!r} 应被判为无需检索，实际返回 {reason!r}"
            # 必须给出理由：reason 是排查"为什么走了这条分支"的唯一线索
            assert reason, f"{q!r} 被判定为无需检索，但没给原因"

    def test_common_knowledge_query_short_circuited_by_gate(self):
        """常识类查询同样被闸门短路。

        这正是原 test_enhanced_mode_valid_query 失败的真正原因：
        它用「什么是LangChain？」想验证 Enhanced 路径，但该问题在 v2.8.3
        起被 needs_rag 判定为「常识问题」直接跳过 RAG——检索器根本没机会执行。
        """
        from src.agents.query_analyzer import needs_rag

        rag_needed, reason = needs_rag("什么是LangChain？")
        assert rag_needed is False, f"常识问题应跳过 RAG，实际返回 {reason!r}"

    def test_technical_query_passes_gates_to_retrieval(self):
        """技术类查询应**通过**闸门、进入检索路径。

        这是原 valid_query 用例里真正有价值的那一半：确认该检索的问题
        不会被闸门误杀。用纯函数断言，不依赖向量库与 LLM，任何环境可跑。

        （端到端链路另有 test_end_to_end_enhanced_mode 覆盖，已标 skip。）
        """
        from src.agents.query_analyzer import needs_rag, is_realtime_query

        q = "混合检索中RRF融合的原理是什么？如何调k值？"
        is_rt, why = is_realtime_query(q)
        assert is_rt is False, f"技术问题不应被判为时效类，实际 {why!r}"

        rag_needed, reason = needs_rag(q)
        assert rag_needed is True, f"技术问题应需要检索，实际被跳过（{reason!r}）"


    def test_config_retrieval_mode(self):
        """测试配置项是否正确加载"""
        from src.config import RETRIEVAL_MODE

        # 默认应该是enhanced
        assert RETRIEVAL_MODE in ['enhanced', 'agentic', 'hybrid'], \
            f"RETRIEVAL_MODE应为3种模式之一，实际: {RETRIEVAL_MODE}"


@pytest.mark.skip(reason="需要真实向量数据库和LLM")
def test_end_to_end_enhanced_mode():
    """端到端测试（需要真实环境）"""
    os.environ['RETRIEVAL_MODE'] = 'enhanced'

    result = query("什么是LangChain？", collection_name="test_kb")

    assert result['answer'], "应返回答案"
    assert 'Enhanced v2.2' in str(result['history']), "应使用Enhanced模式"
    assert result['current_step'] == 'completed'


@pytest.mark.skip(reason="需要真实环境")
def test_mode_comparison():
    """对比3种检索模式（需要真实环境）"""
    test_question = "什么是LangChain的LCEL？"
    results = {}

    for mode in ['enhanced', 'agentic', 'hybrid']:
        os.environ['RETRIEVAL_MODE'] = mode
        result = query(test_question, collection_name="test_kb")
        results[mode] = {
            'answer_length': len(result.get('answer', '')),
            'citations': len(result.get('citations', [])),
            'retrieval_steps': [h for h in result.get('history', []) if 'Retrieved' in h]
        }

    # 验证3种模式都能返回结果
    for mode, data in results.items():
        assert data['answer_length'] > 0, f"{mode}模式应返回答案"
        assert len(data['retrieval_steps']) > 0, f"{mode}模式应有检索步骤"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
