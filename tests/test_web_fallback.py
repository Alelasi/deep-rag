"""Web Fallback 模块测试

2026-09-20 修正说明：本文件有 4 个用例原本断言"失败时返回 2 条 mock 结果"
（未知引擎 / Tavily 无 Key / Serper 无 Key / 空查询）。那是 **v2.9.x 之前**
的"静默造假"行为，已被刻意移除：

    src/retrieval/web_fallback.py 顶部写着——
    「除非显式开启 mock，否则绝不静默返回假数据；真实检索失败时明确报错
      （返回 [] 并记录 error 日志）」

静默返回 mock 的危害很实际：调用方拿到 2 条"结果"，会把它们当作真实网页
证据喂给生成模型，产出一条看起来有据可查、实际全是编的答案。
所以现在的正确行为是**返回空列表**，让"没搜到"这件事如实暴露。

4 个用例已按新行为改写，并保留各分支的等价覆盖（显式 mock 路径由
test_mock_results 与 patch 了检索函数的用例覆盖）。
"""
import pytest

pytestmark = pytest.mark.L2
from unittest.mock import Mock, patch
from src.retrieval.web_fallback import (
    web_search_fallback,
    _search_duckduckgo,
    _search_tavily,
    _search_serper,
    _mock_results,
    DDGS_AVAILABLE,
    REQUESTS_AVAILABLE
)


class TestWebFallback:
    """Web Fallback 测试套件"""

    def test_mock_results(self):
        """测试：Mock 结果生成"""
        results = _mock_results("test query", max_results=3)

        assert len(results) == 3
        assert all(isinstance(r, dict) for r in results)
        assert all("doc_id" in r for r in results)
        assert all("content" in r for r in results)
        assert all("source" in r for r in results)
        assert all("metadata" in r for r in results)
        assert all(r["metadata"]["is_web"] for r in results)
        assert all(r["metadata"]["engine"] == "mock" for r in results)

    def test_web_search_fallback_default(self, monkeypatch):
        """测试：默认使用 DuckDuckGo"""
        # 显式启用兜底并清掉引擎覆盖，避免命中 ENABLE_WEB_FALLBACK=false 早退或未配置 mock 分支
        monkeypatch.setenv("ENABLE_WEB_FALLBACK", "true")
        monkeypatch.delenv("WEB_FALLBACK_ENGINE", raising=False)
        monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)
        # Mock DuckDuckGo to avoid network dependency
        with patch('src.retrieval.web_fallback._search_duckduckgo', return_value=_mock_results("test query", 2)):
            results = web_search_fallback("test query", max_results=2)

            # 应该返回结果（即使DuckDuckGo失败，也会fallback到mock）
            assert len(results) == 2
            assert all(isinstance(r, dict) for r in results)

    def test_web_search_fallback_unknown_engine(self):
        """测试：未知引擎 → 返回空列表（不伪造结果）。

        显式传了 engine 就属于"调用方明确指定"，不属于"未配置"，
        因此不会走离线占位分支，而是报错并返回 []。
        """
        results = web_search_fallback("test query", max_results=2, engine="unknown")

        assert results == []
        # 明确断言"没有假数据"：这是本次改写要守住的不变量
        assert not any(r.get("metadata", {}).get("engine") == "mock" for r in results)

    @pytest.mark.skipif(not DDGS_AVAILABLE, reason="duckduckgo-search not installed")
    def test_search_duckduckgo_structure(self):
        """测试：DuckDuckGo 返回结构"""
        # 即使搜索失败，也应该返回mock结果
        results = _search_duckduckgo("test query", max_results=2)

        assert isinstance(results, list)
        assert len(results) <= 2
        if results:
            assert "doc_id" in results[0]
            assert "content" in results[0]
            assert "source" in results[0]
            assert "metadata" in results[0]

    @pytest.mark.skipif(not REQUESTS_AVAILABLE, reason="requests not installed")
    def test_search_tavily_no_api_key(self):
        """测试：Tavily 无 API Key → 返回空列表（不伪造结果）。

        没配 Key 就调不了付费接口，此时正确做法是"没有结果"，
        而不是造几条占位数据冒充搜索结果。
        """
        with patch.dict('os.environ', {}, clear=True):
            results = _search_tavily("test query", max_results=2)
            assert results == []

    @pytest.mark.skipif(not REQUESTS_AVAILABLE, reason="requests not installed")
    def test_search_serper_no_api_key(self):
        """测试：Serper 无 API Key → 返回空列表（不伪造结果）。同上。"""
        with patch.dict('os.environ', {}, clear=True):
            results = _search_serper("test query", max_results=2)
            assert results == []

    def test_result_format(self):
        """测试：结果格式一致性"""
        results = web_search_fallback("test query", max_results=3)

        for result in results:
            # 必须字段
            assert "doc_id" in result
            assert "content" in result
            assert "source" in result
            assert "page" in result
            assert "metadata" in result

            # 类型检查
            assert isinstance(result["doc_id"], str)
            assert isinstance(result["content"], str)
            assert isinstance(result["source"], str)
            assert isinstance(result["page"], int)
            assert isinstance(result["metadata"], dict)

            # 元数据字段
            assert "is_web" in result["metadata"]
            assert "engine" in result["metadata"]
            assert result["metadata"]["is_web"] is True

    def test_max_results_limit(self, monkeypatch):
        """测试：最大结果数限制"""
        monkeypatch.setenv("ENABLE_WEB_FALLBACK", "true")
        monkeypatch.delenv("WEB_FALLBACK_ENGINE", raising=False)
        monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)
        # Mock to avoid network dependency
        for max_results in [1, 3, 5]:
            with patch('src.retrieval.web_fallback._search_duckduckgo', return_value=_mock_results("test query", max_results)):
                results = web_search_fallback("test query", max_results=max_results)
                assert len(results) == max_results

    def test_empty_query(self):
        """测试：空查询 → 立即返回空列表。

        web_search_fallback 开头就是 `if not q: return []`（去空白后为空即返回），
        既不打网络也不进任何引擎分支——空查询本来就没有可检索的内容，
        返回占位结果只会让上游以为"搜到了东西"。
        """
        results = web_search_fallback("", max_results=2)
        assert isinstance(results, list)
        assert results == []
        # 纯空白同样应被视为空查询
        assert web_search_fallback("   ", max_results=2) == []

    def test_chinese_query(self, monkeypatch):
        """测试：中文查询"""
        monkeypatch.setenv("ENABLE_WEB_FALLBACK", "true")
        monkeypatch.delenv("WEB_FALLBACK_ENGINE", raising=False)
        monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)
        # Mock to avoid network dependency
        with patch('src.retrieval.web_fallback._search_duckduckgo', return_value=_mock_results("什么是向量数据库", 2)):
            results = web_search_fallback("什么是向量数据库", max_results=2)
            assert isinstance(results, list)
            assert len(results) == 2

    def test_long_query(self, monkeypatch):
        """测试：长查询"""
        monkeypatch.setenv("ENABLE_WEB_FALLBACK", "true")
        monkeypatch.delenv("WEB_FALLBACK_ENGINE", raising=False)
        monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)
        long_query = "这是一个非常长的查询 " * 20
        # Mock to avoid network dependency
        with patch('src.retrieval.web_fallback._search_duckduckgo', return_value=_mock_results(long_query, 2)):
            results = web_search_fallback(long_query, max_results=2)
            assert isinstance(results, list)
            assert len(results) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
