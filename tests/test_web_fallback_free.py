"""免费 Web 搜索链路（Google News RSS 等，无 Key）+ 今日硬过滤

⚠️ 本文件的用例都会**真实发起网络请求**（去搜"今日新闻"），因此：
    · 断网 / 被墙 / 代理异常时会失败——这是环境问题，不是代码缺陷
    · 因题目是"今日新闻"，跨零点运行可能因日期翻转而抖动
    · 单次跑得慢（十几秒），不要放进要求快速反馈的 L1 层

2026-09-20 修正：test_auto_cascade_not_mock_for_news 原先直接调
`web_search_fallback(engine="auto")`，但 engine="auto" 会被视为"调用方未指定"，
在 WEB_FALLBACK_ENGINE 未设置、ENABLE_WEB_FALLBACK 未开启的环境里会命中
「完全未配置 → 返回 MOCK 占位」分支——于是它从没真正测过 auto 级联，
只测到了"未配置"这条路。现改为用 monkeypatch 显式打开开关，
让用例名副其实地走真实级联。
"""


def test_google_news_rss_today():
    from src.retrieval.web_fallback import web_search_fallback
    from src.pipeline_routing import filter_real_web_results

    r = web_search_fallback("今日新闻", max_results=5, engine="google_news")
    real = filter_real_web_results(r)
    assert len(real) >= 1
    assert all(not (x.get("metadata") or {}).get("is_mock") for x in real)
    assert any((x.get("metadata") or {}).get("title") for x in real)


def test_auto_cascade_not_mock_for_news(monkeypatch):
    """auto 级联在新闻问题上必须给出**真实**结果，且不带 mock。"""
    from src.retrieval.web_fallback import web_search_fallback
    from src.pipeline_routing import filter_real_web_results

    # 显式打开 Web 兜底，否则 engine="auto" 会走"未配置 → mock"分支，
    # 那样测的就不是级联逻辑了（见文件头说明）。
    # 同时清掉可能存在的引擎指定，确保走的是 auto 级联本身。
    monkeypatch.setenv("ENABLE_WEB_FALLBACK", "true")
    monkeypatch.delenv("WEB_FALLBACK_ENGINE", raising=False)
    monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)

    r = web_search_fallback("今日新闻", max_results=5, engine="auto")
    real = filter_real_web_results(r)
    assert len(real) >= 1, "auto 级联未返回真实结果（检查网络或各免费源可用性）"
    # 核心不变量：级联链路绝不能把 mock 占位当成真实搜索结果交出去
    engines = {(x.get("metadata") or {}).get("engine") for x in real}
    assert "mock" not in engines
    assert all(not (x.get("metadata") or {}).get("is_mock") for x in real)


def test_today_news_all_same_cn_day():
    from src.retrieval.web_fallback import web_search_today_news, today_cn

    day = today_cn()
    r = web_search_today_news("今日新闻", max_results=8)
    assert len(r) >= 1
    for x in r:
        d = (x.get("metadata") or {}).get("date") or ""
        assert d.startswith(day.isoformat()), f"not today: {d} expected {day}"

import pytest
pytestmark = pytest.mark.L2
