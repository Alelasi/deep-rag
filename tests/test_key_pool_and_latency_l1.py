"""L1 单测：Key 池解析/脱敏/冷却 + 429/1305 故障转移 + 流式上下文与默认模型。"""

from __future__ import annotations

import pytest


@pytest.mark.L1
class TestKeyPool:
    def test_detect_and_parse_mixed_formats(self):
        from src.llm.key_pool import parse_key_pool

        raw = "\n".join(
            [
                "# 注释忽略",
                "sk-or-v1-1234567890abcdef1234",
                "gsk_abcdefghijklmnop5678",
                "0123456789abcdef0123456789abcdef.AbCdEf1234567890",
                "amd|https://developer.amd.com.cn/radeon/api/v1|amd-secret-key-9999|Qwen4-35B-A3B",
                "siliconcloud:sf-secret-key-4321",
                "sk-or-v1-1234567890abcdef1234",  # 重复应去重
            ]
        )
        entries = parse_key_pool(raw)
        assert len(entries) == 5
        provs = [e.provider for e in entries]
        assert provs == ["openrouter", "groq", "zhipu", "amd", "siliconcloud"]
        assert entries[3].model == "Qwen4-35B-A3B"
        assert entries[0].masked_key == "···1234"
        assert "1234567890abcdef" not in entries[0].masked_key

    def test_parse_json_array_and_mask_status(self, monkeypatch):
        import json

        from src.llm.key_pool import (
            get_pool_status,
            mark_slot_result,
            parse_key_pool,
            reset_pool_health,
        )

        reset_pool_health()
        secret = "amd-very-secret-token-7788"
        raw = json.dumps(
            [{"provider": "amd", "key": secret, "model": "DeepSeek-V4.1-Flash"}]
        )
        monkeypatch.setenv("LLM_KEY_POOL", raw)
        entries = parse_key_pool(raw)
        assert len(entries) == 1
        mark_slot_result(
            entries[0].slot_id, False, "HTTP 429 code 1305 该模型当前访问量过大"
        )
        st = get_pool_status()
        assert len(st) == 1
        assert st[0]["status"] == "cooldown"
        assert st[0]["cooldown_s"] > 0
        assert secret not in json.dumps(st)
        reset_pool_health()

    def test_402_isolates_slot_longer_than_429(self):
        from src.llm.key_pool import (
            is_slot_available,
            mark_slot_result,
            reset_pool_health,
        )

        reset_pool_health()
        mark_slot_result("sf:1111#0", False, "HTTP 402 insufficient balance")
        assert is_slot_available("sf:1111#0") is False
        mark_slot_result("sf:1111#0", True)
        assert is_slot_available("sf:1111#0") is True
        reset_pool_health()


@pytest.mark.L1
class TestFailoverAndDefaults:
    def test_failover_handles_429_1305_and_1302(self):
        from src.llm.failover import RuntimeFailoverLLM, _is_failover_error

        assert _is_failover_error(RuntimeError("HTTP 429 Too Many Requests"))
        assert _is_failover_error(
            RuntimeError('{"code":"1305","message":"该模型当前访问量过大"}')
        )
        assert _is_failover_error(RuntimeError('{"code":"1302"}'))
        assert _is_failover_error(RuntimeError("HTTP 402 余额不足"))

        class _Boom:
            def invoke(self, _msgs, **_kw):
                raise RuntimeError("HTTP 429 code 1305 访问量过大")

        class _Ok:
            def invoke(self, _msgs, **_kw):
                return "ok-from-fallback"

        llm = RuntimeFailoverLLM(
            [("zhipu:a#0|glm-4.7-flash", _Boom), ("zhipu:b#1|glm-4-flash-250414", _Ok)]
        )
        assert llm.invoke("hi") == "ok-from-fallback"
        assert llm.current_provider == "zhipu:b#1|glm-4-flash-250414"

    def test_default_zhipu_catalog_and_chain_keep_all_models(self, monkeypatch):
        import src.config as cfg
        import src.llm.model_catalog as mc

        monkeypatch.setattr(cfg, "LLM_BACKEND", "zhipu")
        monkeypatch.setattr(cfg, "LLM_MODEL", "")
        monkeypatch.delenv("LLM_KEY_POOL", raising=False)
        chain = cfg.llm_fallback_chain()
        assert chain[0] == "glm-4.5-flash"
        assert {
            "glm-4.5-flash",
            "glm-4.7-flash",
            "glm-4-flash-250414",
            "glm-4-flash",
        }.issubset(set(chain))

        mc._CACHE.pop("zhipu", None)
        res = mc.list_models("zhipu")
        ids = [m["id"] for m in res["models"]]
        assert {
            "glm-4.5-flash",
            "glm-4.7-flash",
            "glm-4-flash-250414",
            "glm-4-flash",
        }.issubset(set(ids))

    def test_generator_stream_skips_same_model_invoke_on_error(self, monkeypatch):
        import src.agents.generator as gen

        invoke_called = {"n": 0}

        class _BrokenStream:
            def stream(self, _msgs):
                raise RuntimeError("stream timeout")

            def invoke(self, _msgs):
                invoke_called["n"] += 1
                raise AssertionError("should not retry invoke on same broken model")

        monkeypatch.setattr(gen, "get_llm", lambda temperature=None: _BrokenStream())
        docs = [
            {
                "content": "牛顿第二定律是 F=ma。",
                "source": "phys.md",
                "page": 1,
                "relevance_score": 0.9,
            }
        ]
        out = "".join(gen.generate_answer_stream("F=ma?", docs))
        assert invoke_called["n"] == 0
        assert out.strip()

    def test_auto_smart_routes_by_question_type_profile_and_latency(self, monkeypatch):
        from src.llm import auto_selector as sel
        from src.llm import key_pool as kp

        kp.reset_pool_health()
        sel.reset_auto_selector_stats()
        monkeypatch.setenv(
            "ZHIPU_API_KEY", "0123456789abcdef0123456789abcdef.AbCdEf1234567890"
        )
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("SEA_LION_API_KEY", raising=False)
        monkeypatch.delenv("LLM_KEY_POOL", raising=False)

        cands = sel.collect_candidates()
        assert all(
            c.provider != "local_cb" and "hy4" not in c.model.lower() for c in cands
        )

        fast_pick = sel.rank_candidates(question_type="factual", profile="balanced")[0]
        assert fast_pick.model == "glm-4-flash-250414"

        strong_pick = sel.rank_candidates(
            question_type="comparison", profile="balanced"
        )[0]
        assert strong_pick.model == "glm-4.5-flash"

        prec_pick = sel.rank_candidates(question_type="factual", profile="precise")[0]
        assert prec_pick.model == "glm-4.5-flash"

        # 实测 250414 变慢后，自动把 glm-4-flash 排到前面
        sel.record_latency("zhipu:glm-4-flash-250414", 9.5)
        sel.record_latency("zhipu:glm-4-flash", 0.7)
        reranked = sel.rank_candidates(question_type="factual", profile="fast")[0]
        assert reranked.model == "glm-4-flash"

        # 冷却槽位自动沉底
        kp.mark_slot_result("zhipu:glm-4-flash", False, "HTTP 429 code 1305")
        after_cd = sel.rank_candidates(question_type="factual", profile="fast")[0]
        assert after_cd.model == "glm-4-flash-250414"

    def test_auto_smart_last_used_not_overwritten_by_read_only_rank(self, monkeypatch):
        from src.llm import auto_selector as sel
        from src.llm import key_pool as kp

        kp.reset_pool_health()
        sel.reset_auto_selector_stats()
        monkeypatch.setenv(
            "ZHIPU_API_KEY", "0123456789abcdef0123456789abcdef.AbCdEf1234567890"
        )
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("LLM_KEY_POOL", raising=False)

        sel.set_last_used_model(
            "zhipu:glm-4-flash|glm-4-flash", question_type="factual", profile="fast"
        )
        # 模拟 GET /settings/llm 调 llm_fallback_chain()（record_choice=False）
        _ = sel.rank_candidates(question_type="", profile="", record_choice=False)
        last = sel.get_last_choice()
        assert last["model"] == "glm-4-flash"
        assert last["slot"] == "zhipu:glm-4-flash"

    def test_fact_check_and_citation_match_traditional_source(self):
        from src.agents.citation_extractor import locate_best_snippet
        from src.agents.fact_checker import check_facts_offline

        src = [
            {
                "source": "物理学\\wiki\\牛頓第二運動定律.md",
                "content": "牛頓第二運動定律指出，物體所受到的外力等於動量對時間的一階導數。當物體質量保持不變時，動量對時間的導數可以簡化為質量與加速度的乘積，即 F=ma。",
            }
        ]
        ans = "【直接回答】\n牛顿第二定律之所以是F=ma，是因为当物体质量不变时，力等于动量对时间的一阶导数，这可以简化为质量与加速度的乘积形式[1]。"
        res = check_facts_offline(ans, src)
        assert res["passed"] is True
        assert res["hallucination_score"] < 0.3
        _, _, _, match_score = locate_best_snippet(ans, src[0]["content"], 200)
        assert match_score >= 0.35

    def test_format_provider_label_dedups_internal_slot(self):
        import scripts.api as api_mod

        assert (
            api_mod._format_provider_label(
                "zhipu:glm-4-flash-250414|glm-4-flash-250414"
            )
            == "zhipu/glm-4-flash-250414"
        )
        assert (
            api_mod._format_provider_label("zhipu:abc123#0|glm-4.5-flash")
            == "zhipu/glm-4.5-flash"
        )
        assert api_mod._format_provider_label("glm-4.5-flash") == "glm-4.5-flash"

    def test_last_choice_no_cross_provider_leak_and_clear_on_switch(self):
        import src.config as cfg
        import src.llm.auto_selector as sel

        sel.set_last_used_model(
            "openrouter:demo#0|qwen-free", question_type="factual", profile="fast"
        )
        sel.set_last_used_model(
            "glm-4.5-flash", question_type="factual", profile="fast"
        )
        last = sel.get_last_choice()
        # 裸模型名切换不得继承上一个厂商 openrouter
        assert last["provider"] == ""
        assert last["model"] == "glm-4.5-flash"

        old_backend, old_model = cfg.LLM_BACKEND, cfg.LLM_MODEL
        try:
            ok, err = cfg.set_runtime_llm("zhipu", "glm-4.5-flash")
            assert ok and err == ""
            assert sel.get_last_choice() == {}
        finally:
            cfg.set_runtime_llm(old_backend, old_model)

    def test_quick_commit_push_proxy_fallback(self, monkeypatch):
        from types import SimpleNamespace

        import scripts.quick_commit_push as qcp

        calls = []

        def _fake_git(args, *, capture=False, env=None, timeout=120):
            calls.append((list(args), dict(env or {}), timeout))
            if args and args[0] == "-c":
                return SimpleNamespace(returncode=1)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(qcp, "_git", _fake_git)
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
        assert qcp._push_with_fallback(direct_timeout=5, proxy_timeout=10) is True
        assert len(calls) == 2
        assert "HTTPS_PROXY" not in calls[0][1]
        assert calls[1][0] == ["push"]
        assert calls[1][1].get("HTTPS_PROXY") == "http://127.0.0.1:7890"
