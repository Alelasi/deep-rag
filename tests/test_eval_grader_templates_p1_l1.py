"""L1 离线单测：补齐 P1/P2 核心模块离线分支覆盖率（纯离线、全隔离、禁网哨兵下通过）。

覆盖目标：
1. src.evaluation.ragas_evaluator (RAGASEvaluator 四指标 / evaluate_batch / save_results / print_report / evaluate_from_state)
2. src.agents.doc_grader (grade_documents LLM 合法/单对象/Ollama/非法JSON/异常回退与 _get_doc_field / grade_documents_offline)
3. src.agents.error_book (ErrorBook record 去重保订正 / _classify_error 全类型 / get_similar_errors / get_correction_hint / mark_corrected / 损毁 JSON 容错)
4. src.retrieval.parsers.pptx (注入桩 pptx.Presentation 覆盖 _slide_title / 文本框提取 / 坏页容错 / 空文件与 MAX_SLIDES 截断)
5. src.llm.prompt_templates (PromptTemplate / PromptBuilder / PromptTemplates 六大工厂方法 / PromptVersionControl 注册、性能对比与全局单例)
6. src.tools.modules.prompt_manager (PromptManager save_prompt / load_prompt / list_versions / compare_versions / get_prompt_ab / init_default_prompts)
7. src.retrieval.hybrid (HybridRetriever BM25 + 向量检索 RRF 融合排序、同 id 覆盖、空库与子集合异常容错)
"""

from __future__ import annotations

import builtins
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

pytestmark = pytest.mark.L1


# ---------------------------------------------------------------------------
# 1. src.evaluation.ragas_evaluator
# ---------------------------------------------------------------------------
class TestRagasEvaluatorOffline:
    def test_tokenize_and_individual_metrics_edges(self):
        from src.evaluation.ragas_evaluator import RAGASEvaluator, _tokenize_zh

        assert _tokenize_zh("") == set()
        tokens = _tokenize_zh("RAG 检索增强生成 A")
        assert "rag" in tokens
        assert "检索" in tokens

        ev = RAGASEvaluator()
        # 空值与拒答分支
        assert ev.evaluate_answer_relevancy("", "答案", []) == 0.0
        assert ev.evaluate_answer_relevancy("问题", "", []) == 0.0
        assert ev.evaluate_answer_relevancy("什么是向量库？", "抱歉，知识库与外部检索均未找到可靠依据。", []) == 0.25
        assert ev.evaluate_answer_relevancy("！！！", "这是一段正常回答文本。", []) == 0.0
        assert ev.evaluate_answer_relevancy("什么是量子纠缠物理现象", "短答", []) == 0.0
        assert ev.evaluate_answer_relevancy("什么是量子纠缠", "完全不相关的一段文本说明内容", []) == 0.0

        # 长度惩罚分支 (>500 与 >1000)
        base_ans = "量子纠缠是量子力学中的核心现象。"
        score_normal = ev.evaluate_answer_relevancy("量子纠缠", base_ans, [])
        score_mid = ev.evaluate_answer_relevancy("量子纠缠", base_ans + "补" * 520, [])
        score_long = ev.evaluate_answer_relevancy("量子纠缠", base_ans + "补" * 1020, [])
        assert score_normal > score_mid >= score_long > 0

        # context_precision（位置敏感 MAP@K：[rel, irrel] -> 1.0，[irrel, rel] -> 0.5）
        assert ev.evaluate_context_precision("q", []) == 0.0
        ctxs = [
            {"content": "量子纠缠定义", "grade": "relevant"},
            {"content": "无关天气", "grade": "irrelevant"},
        ]
        assert ev.evaluate_context_precision("q", ctxs) == 1.0
        assert ev.evaluate_context_precision("q", list(reversed(ctxs))) == 0.5

        # context_recall 四路分支：空 / ground_truth / answer / 默认 relevant 计数
        assert ev.evaluate_context_recall([]) == 0.0
        assert ev.evaluate_context_recall(ctxs, ground_truth="量子") == 1.0
        assert ev.evaluate_context_recall(ctxs, answer="量子") == 1.0
        assert ev.evaluate_context_recall(ctxs) == pytest.approx(0.333, abs=0.001)
        assert ev.evaluate_context_recall([{"content": "x", "grade": "irrelevant"}]) == 0.0

        # faithfulness 四路分支：空 / hallucination_score / 全停用词 / 中英混合分词匹配（防退回空格 split）
        assert ev.evaluate_faithfulness("", ctxs) == 0.0
        assert ev.evaluate_faithfulness("ans", []) == 0.0
        assert ev.evaluate_faithfulness("ans", ctxs, hallucination_score=0.2) == 0.8
        assert ev.evaluate_faithfulness("的 是 在", ctxs) == 0.5
        assert ev.evaluate_faithfulness("量子纠缠定义 other_word", [{"content": "量子纠缠定义"}]) == 0.667
        # 纯中文无空格句与上下文部分重叠时，得分须落在 (0, 1) 而非 0.0
        zh_partial = ev.evaluate_faithfulness(
            "量子纠缠是物理现象，今天天气很好",
            [{"content": "量子纠缠是量子力学中的核心现象。"}],
        )
        assert 0.0 < zh_partial < 1.0

    def test_tokenize_without_jieba_and_batch_save_report_state(self, tmp_path, monkeypatch):
        from src.evaluation.ragas_evaluator import RAGASEvaluator, _tokenize_zh, evaluate_from_state

        real_import = builtins.__import__

        def _no_jieba(name, *args, **kwargs):
            if name == "jieba":
                raise ImportError("no jieba")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _no_jieba)
        fallback_tokens = _tokenize_zh("向量检索 A")
        assert "向量" in fallback_tokens and "检索" in fallback_tokens
        monkeypatch.undo()

        ev = RAGASEvaluator()
        batch = ev.evaluate_batch(
            [
                {
                    "question": "什么是 Qdrant？",
                    "answer": "Qdrant 是高性能向量数据库。",
                    "contexts": [{"content": "Qdrant 是高性能向量数据库。", "grade": "relevant"}],
                    "ground_truth": "Qdrant 是向量数据库",
                },
                {
                    "question": "什么是 BM25？",
                    "answer": "BM25 是词面相关性排序算法。",
                    "contexts": [{"content": "BM25 是词面相关性排序算法。", "grade": "relevant"}],
                    "hallucination_score": 0.1,
                },
            ]
        )
        assert batch["total_cases"] == 2
        assert len(batch["individual_results"]) == 2
        assert batch["average_metrics"]["ragas_score"] > 0.5

        out_file = tmp_path / "reports" / "ragas.json"
        ev.save_results(str(out_file))
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert len(saved) == 2

        # 覆盖 print_report 批量与单条两分支
        ev.print_report(batch)
        ev.print_report(batch["individual_results"][0])

        # evaluate_from_state 正常与空状态兜底
        res_state = evaluate_from_state(
            {
                "question": "什么是 RRF？",
                "answer": "RRF 是倒数排序融合。",
                "graded_docs": [{"content": "RRF 是倒数排序融合。", "grade": "relevant"}],
                "hallucination_score": 0.0,
            }
        )
        assert res_state["faithfulness"] == 1.0
        assert res_state["ragas_score"] > 0.5

        empty_state = evaluate_from_state({})
        assert empty_state["ragas_score"] == 0.0


# ---------------------------------------------------------------------------
# 2. src.agents.doc_grader
# ---------------------------------------------------------------------------
class TestDocGraderOffline:
    def test_grade_documents_llm_branches_and_fallbacks(self, monkeypatch):
        import src.agents.doc_grader as dg
        import src.config as cfg

        assert dg.grade_documents("任何问题", []) == []

        docs = [
            {"id": "d1", "text": "Qdrant 支持向量检索与过滤查询", "file": "qdrant.md", "chunk": 1, "metadata": {"k": "v"}},
            {"doc_id": "d2", "content": "今日天气晴朗微风", "source": "weather.txt", "page": 2},
        ]

        # 1. get_llm 返回 None -> 回退离线评分
        monkeypatch.setattr(dg, "get_llm", lambda temperature=0.0: None)
        offline_res = dg.grade_documents("Qdrant 向量检索", docs)
        assert [r["doc_id"] for r in offline_res] == ["d1", "d2"]
        assert offline_res[0]["grade"] == "relevant"
        assert offline_res[0]["metadata"] == {"k": "v"}

        # 2. LLM 返回合法 JSON 数组（含无效 index 与顺序补齐分支）
        class _JsonLLM:
            def __init__(self, payload: str):
                self.payload = payload

            def invoke(self, _messages):
                return SimpleNamespace(content=self.payload)

        monkeypatch.setattr(cfg, "LLM_BACKEND", "openai")
        monkeypatch.setattr(
            dg,
            "get_llm",
            lambda temperature=0.0: _JsonLLM(
                '```json\n'
                '[{"index": "bad"}, '
                '{"index": 1, "grade": "relevant", "relevance_score": 0.92, "reasoning": "直接命中"}, '
                '{"grade": "irrelevant", "relevance_score": 0.05, "reasoning": "无关"}]\n'
                "```"
            ),
        )
        # 确认 _invoke_batch 中的 grade_map 与顺序回落：index=1 命中第1篇，第2篇用 grades_data[1] 或顺序回落
        monkeypatch.setattr(
            dg,
            "get_llm",
            lambda temperature=0.0: _JsonLLM(
                '[{"index": 1, "grade": "relevant", "relevance_score": 0.92, "reasoning": "直接命中"}, '
                '{"index": "not_int", "grade": "irrelevant", "relevance_score": 0.05, "reasoning": "无关"}]'
            ),
        )
        ok_res = dg.grade_documents("Qdrant 向量检索", docs)
        assert ok_res[0]["grade"] == "relevant"
        assert ok_res[0]["relevance_score"] == pytest.approx(0.92)
        assert ok_res[1]["grade"] == "irrelevant"

        # 3. LLM 返回单个 JSON 对象（非数组）
        monkeypatch.setattr(
            dg,
            "get_llm",
            lambda temperature=0.0: _JsonLLM(
                '{"index": 1, "grade": "ambiguous", "relevance_score": 0.55, "reasoning": "单对象"}'
            ),
        )
        single_res = dg.grade_documents("Qdrant", [docs[0]])
        assert len(single_res) == 1
        assert single_res[0]["grade"] == "ambiguous"

        # 4. Ollama 后端分流分支
        monkeypatch.setattr(cfg, "LLM_BACKEND", "ollama")
        monkeypatch.setattr(cfg, "LLM_MODEL", "qwen2.5:7b")
        import src.llm.ollama_helper as oh

        monkeypatch.setattr(
            oh,
            "ollama_chat",
            lambda *_args, **_kwargs: (
                '[{"index": 1, "grade": "relevant", "relevance_score": 0.88, "reasoning": "ollama"}]',
                "",
            ),
        )
        monkeypatch.setattr(dg, "get_llm", lambda temperature=0.0: object())
        ollama_res = dg.grade_documents("Qdrant", [docs[0]])
        assert ollama_res[0]["reasoning"] == "ollama"

        # 5. 非法 JSON -> 回退离线评分
        monkeypatch.setattr(cfg, "LLM_BACKEND", "openai")
        monkeypatch.setattr(dg, "get_llm", lambda temperature=0.0: _JsonLLM("完全不是 JSON 的乱码输出"))
        bad_json_res = dg.grade_documents("Qdrant 向量检索", docs)
        assert bad_json_res[0]["reasoning"].startswith("keyword overlap:")

        # 6. invoke 抛异常 -> 回退离线评分
        class _BoomLLM:
            def invoke(self, _messages):
                raise ValueError("unexpected bad format")

        monkeypatch.setattr(dg, "get_llm", lambda temperature=0.0: _BoomLLM())
        boom_res = dg.grade_documents("Qdrant 向量检索", docs)
        assert boom_res[0]["grade"] == "relevant"

    def test_get_doc_field_and_offline_thresholds(self):
        from src.agents.doc_grader import _get_doc_field, check_confidence, grade_documents_offline

        assert _get_doc_field({"page_content": "abc"}, "content") == "abc"
        assert _get_doc_field({}, "missing_field", "fallback") == "fallback"

        # 覆盖 ambiguous (0.1 <= coverage < 0.3) 与 check_confidence
        docs = [{"doc_id": "d1", "content": "Alpha 与其他无关词汇一二三四五六七八", "source": "s.md", "page": 1}]
        graded = grade_documents_offline("Alpha Beta Gamma Delta Epsilon Zeta", docs)
        assert graded[0]["grade"] == "ambiguous"
        assert check_confidence(graded) is True
        assert check_confidence([]) is True
        assert check_confidence([{"relevance_score": 0.8}]) is False


# ---------------------------------------------------------------------------
# 3. src.agents.error_book
# ---------------------------------------------------------------------------
class TestErrorBookOffline:
    def test_record_dedup_classification_similarity_hint_and_persistence(self, tmp_path, monkeypatch):
        from src.agents.error_book import ErrorBook

        # 损坏 JSON 文件应安全回落空记录
        book_path = tmp_path / "err" / "error_book.json"
        book_path.parent.mkdir(parents=True)
        book_path.write_text("{corrupt json", encoding="utf-8")

        book = ErrorBook(storage_path=str(book_path))
        assert book.records == []
        assert book.get_similar_errors("任何问题") == []
        assert book.get_correction_hint("任何问题") == ""

        # 五种错误分类覆盖
        r_gap = book.record("什么是知识图谱？", "不知道", {"retrieved_docs": []})
        assert r_gap["error_type"] == "knowledge_gap"

        r_grade = book.record(
            "什么是重排？",
            "答错了",
            {"retrieved_docs": [{"doc_id": "1"}], "relevant_count": 0},
        )
        assert r_grade["error_type"] == "grading_error"

        r_hall = book.record(
            "什么是向量索引？",
            "幻觉回答",
            {"retrieved_docs": [{"doc_id": "1"}], "relevant_count": 1, "hallucination_score": 0.6},
        )
        assert r_hall["error_type"] == "hallucination"

        r_fc = book.record(
            "什么是混合检索？",
            "事实错误",
            {
                "retrieved_docs": [{"doc_id": "1"}],
                "relevant_count": 1,
                "hallucination_score": 0.1,
                "fact_check_passed": False,
                "fact_check_confidence": 0.9,
            },
        )
        assert r_fc["error_type"] == "fact_check_fail"

        r_unk_conf0 = book.record(
            "什么是语义分块？",
            "未校验",
            {
                "retrieved_docs": [{"doc_id": "1"}],
                "relevant_count": 1,
                "hallucination_score": 0.0,
                "fact_check_passed": False,
                "fact_check_confidence": 0.0,
            },
        )
        assert r_unk_conf0["error_type"] == "unknown"

        r_unk_pass = book.record(
            "什么是多租户？",
            "未知异常",
            {
                "retrieved_docs": [{"doc_id": "1"}],
                "relevant_count": 1,
                "hallucination_score": 0.0,
                "fact_check_passed": True,
                "fact_check_confidence": 1.0,
            },
        )
        assert r_unk_pass["error_type"] == "unknown"

        # mark_corrected 正常与不存在 ID 分支
        book.mark_corrected(r_gap["id"], "应从图谱定义与三元组结构作答")
        book.mark_corrected("nonexistent_id", "ignored")

        # 同一问题再次 record 必须原位更新且保留 corrected 状态
        r_gap_again = book.record("什么是知识图谱？", "还是错", {"retrieved_docs": []})
        assert r_gap_again["corrected"] is True
        assert r_gap_again["correction"] == "应从图谱定义与三元组结构作答"
        assert sum(1 for r in book.records if r["id"] == r_gap["id"]) == 1

        # 假 embedder 覆盖 get_similar_errors 与 get_correction_hint
        class _FakeEmbedder:
            def encode(self, texts):
                vecs = []
                for t in texts:
                    if "知识图谱" in t:
                        vecs.append([1.0, 0.0, 0.0])
                    elif "重排" in t:
                        vecs.append([0.6, 0.8, 0.0])
                    else:
                        vecs.append([0.0, 0.0, 1.0])
                return np.array(vecs, dtype=float)

        monkeypatch.setattr(book, "_get_embedder", lambda: _FakeEmbedder())
        similar = book.get_similar_errors("请解释知识图谱概念", top_k=2)
        assert len(similar) == 2
        assert similar[0]["id"] == r_gap["id"]
        assert similar[0]["similarity"] == pytest.approx(1.0)
        assert "_embedding" not in similar[0]

        hint = book.get_correction_hint("请解释知识图谱概念")
        assert "[历史错题-已修正]" in hint
        assert "应从图谱定义与三元组结构作答" in hint
        assert "[历史错题-未修正]" in hint

        # 从持久化 JSON 重新加载验证
        reloaded = ErrorBook(storage_path=str(book_path))
        assert len(reloaded.records) == 6
        assert next(r for r in reloaded.records if r["id"] == r_gap["id"])["corrected"] is True

    def test_error_book_embedder_failure_and_save_error(self, tmp_path, monkeypatch):
        from src.agents.error_book import ErrorBook

        book = ErrorBook(storage_path=str(tmp_path / "eb.json"))
        book.record("测试问题", "测试答案", {"retrieved_docs": []})

        monkeypatch.setattr(
            "src.ui.model_cache.get_embedding_model",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no model")),
        )
        assert book.get_similar_errors("测试问题") == []

        # save 遇 OSError 不应崩溃
        monkeypatch.setattr("builtins.open", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")))
        book.save()


# ---------------------------------------------------------------------------
# 4. src.retrieval.parsers.pptx
# ---------------------------------------------------------------------------
class TestPptxParserOffline:
    def test_pptx_parse_titles_text_tables_bad_slides_empty_and_truncation(self, tmp_path, monkeypatch):
        # 构造最小桩 pptx 模块，完全离线导入并测试 src.retrieval.parsers.pptx
        fake_pptx = ModuleType("pptx")

        class _FakeTextFrame:
            def __init__(self, text: str):
                self.text = text

        class _FakeShape:
            def __init__(self, text: str | None = None, has_tf: bool = True, boom: bool = False):
                self.has_text_frame = has_tf
                self._text = text
                self._boom = boom

            @property
            def text_frame(self):
                if self._boom:
                    raise RuntimeError("corrupt shape")
                return _FakeTextFrame(self._text or "")

        class _FakeTitleShape:
            def __init__(self, text: str | None, boom: bool = False):
                self._text = text
                self._boom = boom

            @property
            def text(self):
                if self._boom:
                    raise ValueError("broken title")
                return self._text

        class _FakeShapes(list):
            def __init__(self, items, title=None, title_boom: bool = False):
                super().__init__(items)
                self._title = title
                self._title_boom = title_boom

            @property
            def title(self):
                if self._title_boom:
                    raise AttributeError("no title")
                return self._title

        class _FakeSlide:
            def __init__(self, shapes):
                self.shapes = shapes

        slides_registry = {}

        def _fake_presentation(path_str: str):
            return SimpleNamespace(slides=slides_registry[path_str])

        fake_pptx.Presentation = _fake_presentation
        monkeypatch.setitem(sys.modules, "pptx", fake_pptx)
        monkeypatch.delitem(sys.modules, "src.retrieval.parsers.pptx", raising=False)

        import src.retrieval.parsers.pptx as pptx_parser
        from src.retrieval.parsers import get_parser, parse_file

        assert get_parser(".pptx") is pptx_parser.parse

        # 正常文件：写最小合法 ZIP 容器以通过 OOXML Zip Bomb 安全预检
        import zipfile

        sample = tmp_path / "deck.pptx"
        with zipfile.ZipFile(sample, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
        slides_registry[str(sample)] = [
            _FakeSlide(
                _FakeShapes(
                    [
                        _FakeShape("系统架构\n总览"),
                        _FakeShape("表头A | 表头B\n数据1 | 数据2"),
                        _FakeShape("ignored", has_tf=False),
                    ],
                    title=_FakeTitleShape("第一页\n标题"),
                )
            ),
            _FakeSlide(_FakeShapes([_FakeShape("   ")], title=None)),  # 空白页跳过
            _FakeSlide(_FakeShapes([_FakeShape(boom=True)], title=_FakeTitleShape("坏页"))),  # 坏页跳过
            _FakeSlide(_FakeShapes([_FakeShape("无标题正文")], title=None)),  # 回落第4页幻灯片
            _FakeSlide(_FakeShapes([_FakeShape("title_attr_err")], title_boom=True)),
            _FakeSlide(_FakeShapes([_FakeShape("title_text_err")], title=_FakeTitleShape("", boom=True))),
        ]

        blocks = parse_file(sample)
        assert len(blocks) == 4
        assert blocks[0] == {
            "text": "系统架构\n总览\n表头A | 表头B\n数据1 | 数据2",
            "file_page": 1,
            "section": "第一页 标题",
            "ext": ".pptx",
        }
        assert blocks[1]["file_page"] == 4
        assert blocks[1]["section"] == "第4页幻灯片"
        assert blocks[2]["section"] == "第5页幻灯片"
        assert blocks[3]["section"] == "第6页幻灯片"

        # 空文件返回 []
        empty_pptx = tmp_path / "empty.pptx"
        with zipfile.ZipFile(empty_pptx, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
        slides_registry[str(empty_pptx)] = []
        assert pptx_parser.parse(empty_pptx) == []

        # MAX_SLIDES 截断分支
        monkeypatch.setattr(pptx_parser, "MAX_SLIDES", 2)
        trunc_pptx = tmp_path / "many.pptx"
        with zipfile.ZipFile(trunc_pptx, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
        slides_registry[str(trunc_pptx)] = [
            _FakeSlide(_FakeShapes([_FakeShape(f"slide {i}")], title=_FakeTitleShape(f"T{i}")))
            for i in range(4)
        ]
        trunc_blocks = pptx_parser.parse(trunc_pptx)
        assert [b["file_page"] for b in trunc_blocks] == [1, 2]


# ---------------------------------------------------------------------------
# 5. src.llm.prompt_templates
# ---------------------------------------------------------------------------
class TestPromptTemplatesOffline:
    def test_builder_template_render_and_static_factories(self):
        from src.llm.prompt_templates import PromptBuilder, PromptTemplates

        tpl = (
            PromptBuilder("custom_test")
            .role("测试专家")
            .task("回答：{question}")
            .context("上下文：{context}")
            .format("JSON")
            .constraint("只基于证据")
            .example("Q", "A", description="基础示例")
            .build()
        )
        rendered = tpl.render({"question": "什么是RAG", "context": "检索增强生成"})
        assert "## 角色\n测试专家" in rendered
        assert "回答：什么是RAG" in rendered
        assert "上下文：检索增强生成" in rendered
        assert "【基础示例】" in rendered

        as_dict = tpl.to_dict()
        assert as_dict["name"] == "custom_test"
        assert as_dict["examples_count"] == 1
        assert as_dict["constraints_count"] == 1

        # 六个静态工厂方法
        assert "1-3句话" in PromptTemplates.rag_answer("什么是RRF", "RRF文档", style="concise")
        assert "背景、分析" in PromptTemplates.rag_answer("什么是RRF", "RRF文档", style="unknown")
        assert "待验证声明：地球是圆的" in PromptTemplates.fact_check("地球是圆的", "百科证据")
        assert "python工程师" in PromptTemplates.code_review("print(1)", language="python")
        assert "不超过100字" in PromptTemplates.summarize("长文本内容", max_length=100)
        assert "金融领域的翻译" in PromptTemplates.translate("资产负债表", target_lang="英文", domain="金融")
        assert "verdict" in PromptTemplates.dual_agent_compare("Q", "A1", "A2")

    def test_prompt_version_control_register_compare_and_singleton(self, monkeypatch):
        import src.llm.prompt_templates as pt
        from src.llm.prompt_templates import PromptBuilder, PromptVersionControl, get_prompt_version_control

        monkeypatch.setattr(pt, "_version_control", None)
        vc1 = get_prompt_version_control()
        vc2 = get_prompt_version_control()
        assert vc1 is vc2

        vc = PromptVersionControl()
        assert vc.get_latest("missing") is None
        assert vc.compare_versions("missing", "h1", "h2") == {"error": "版本不存在"}

        t1 = PromptBuilder("rag").role("角色1").task("任务1").build()
        t1.version = "1.0"
        t2 = PromptBuilder("rag").role("角色2").task("任务2").build()
        t2.version = "2.0"

        h1 = vc.save_version(t1)
        h2 = vc.save_version(t2)
        assert vc.get_latest("rag").hash == h2
        assert vc.get_version("rag", h1).version == "1.0"
        assert len(vc.list_versions("rag")) == 2

        vc.record_performance("rag", h1, {"accuracy": 0.80, "error_rate": 0.20})
        vc.record_performance("rag", h2, {"accuracy": 0.95, "error_rate": 0.05})

        cmp_res = vc.compare_versions("rag", h1, h2)
        assert cmp_res["differences"]["accuracy"]["diff"] == pytest.approx(0.15)
        assert cmp_res["differences"]["accuracy"]["improved"] is True
        assert cmp_res["differences"]["error_rate"]["diff"] == pytest.approx(-0.15)
        assert cmp_res["differences"]["error_rate"]["improved"] is True


# ---------------------------------------------------------------------------
# 6. src.tools.modules.prompt_manager
# ---------------------------------------------------------------------------
class TestPromptManagerOffline:
    def test_save_load_versions_compare_ab_and_singleton(self, tmp_path, monkeypatch):
        import src.tools.modules.prompt_manager as pm_mod
        from src.tools.modules.prompt_manager import PromptManager, init_default_prompts

        mgr = PromptManager(prompts_dir=str(tmp_path / "prompts"))
        assert mgr.list_versions("sys") == []
        assert mgr.get_version_info("sys", "v1") is None
        with pytest.raises(ValueError, match="没有任何版本"):
            mgr.get_latest_version("sys")
        with pytest.raises(ValueError, match="不存在"):
            mgr.get_prompt_ab("sys")
        with pytest.raises(FileNotFoundError):
            mgr.load_prompt("sys", version="v99")

        # 保存两版 + 覆盖同版本清缓存测试
        mgr.save_prompt("sys", "v1", "Line1\nHello {{name}}", description="初版", author="qa")
        assert mgr.get_prompt("sys", variables={"name": "World"}) == "Line1\nHello World"
        # 二次读取命中 self.cache
        assert mgr.load_prompt("sys", version="v1") == "Line1\nHello {{name}}"

        # 仅单版本时 get_prompt_ab 固定返回 v1
        ab_ver, ab_text = mgr.get_prompt_ab("sys", ratio=0.0)
        assert ab_ver == "v1" and "Hello" in ab_text

        mgr.save_prompt("sys", "v2", "Line1\nLine2\nHi {{name}}", description="二版", author="qa")
        assert mgr.list_versions("sys") == ["v1", "v2"]
        assert mgr.get_latest_version("sys") == "v2"
        assert mgr.get_version_info("sys", "v2")["description"] == "二版"
        assert mgr.get_version_info("sys", "v3") is None

        # 重新加载 metadata.json 持久化
        mgr_reloaded = PromptManager(prompts_dir=str(tmp_path / "prompts"))
        assert mgr_reloaded.list_versions("sys") == ["v1", "v2"]

        # compare_versions
        diff = mgr_reloaded.compare_versions("sys", "v1", "v2")
        assert diff["lines1"] == 2
        assert diff["lines2"] == 3
        assert diff["diff_lines"] == 1

        # get_prompt_ab 控制随机分流
        monkeypatch.setattr(pm_mod.random, "random", lambda: 0.1)
        assert mgr_reloaded.get_prompt_ab("sys", ratio=0.5)[0] == "v1"
        monkeypatch.setattr(pm_mod.random, "random", lambda: 0.9)
        assert mgr_reloaded.get_prompt_ab("sys", ratio=0.5)[0] == "v2"

        # init_default_prompts
        init_default_prompts(mgr_reloaded)
        assert mgr_reloaded.get_latest_version("system_prompt") == "v1"

        # 测试全局入口 _get_pm 指向 tmp_path
        monkeypatch.setattr(pm_mod, "_pm", mgr_reloaded)
        assert "Hi Alice" in pm_mod.get_pipeline_prompt("sys", variables={"name": "Alice"})
        assert pm_mod.get_pipeline_prompt_ab("sys", ratio=0.0)[0] == "v2"


# ---------------------------------------------------------------------------
# 7. src.retrieval.hybrid
# ---------------------------------------------------------------------------
class TestHybridRetrieverOffline:
    def test_hybrid_retrieve_fusion_and_empty_branches(self):
        from src.retrieval.hybrid import HybridRetriever

        class _FakeBM25:
            def __init__(self, scores):
                self._scores = scores

            def get_scores(self, _tokens):
                return self._scores

        class _FakeCol:
            def __init__(self, name: str, count_val: int, query_res=None, fail_count: bool = False, fail_query: bool = False):
                self.name = name
                self._count = count_val
                self._query_res = query_res
                self._fail_count = fail_count
                self._fail_query = fail_query

            def count(self):
                if self._fail_count:
                    raise RuntimeError("count error")
                return self._count

            def query(self, **_kwargs):
                if self._fail_query:
                    raise RuntimeError("query error")
                return self._query_res

        class _FakeEmbedder:
            def encode(self, texts, convert_to_numpy=True):
                return np.array([[0.1, 0.2] for _ in texts])

        bm25_docs = [
            {"doc_id": "d1", "content": "BM25 版本文档一", "source": "a.md", "page": 1},
            {"doc_id": "d2", "content": "仅 BM25 命中文档二", "source": "b.md", "page": 2},
            {"doc_id": "d3", "content": "零分文档", "source": "c.md", "page": 3},
        ]

        col_empty = _FakeCol("sub_empty", 0)
        col_bad_cnt = _FakeCol("sub_bad_cnt", 1, fail_count=True)
        col_bad_qry = _FakeCol("sub_bad_qry", 2, fail_query=True)
        col_ok = _FakeCol(
            "sub_ok",
            2,
            query_res={
                "ids": [["d1", "d4"]],
                "documents": [["Vector 版本文档一", "仅向量命中文档四"]],
                "metadatas": [[{"source": "a_vec.md", "page": 10}, {"source": "d.md", "page": 4}]],
                "distances": [[0.12, 0.35]],
            },
        )

        mock_indexer = MagicMock()
        mock_indexer.get_bm25.return_value = (_FakeBM25([5.0, 2.0, 0.0]), bm25_docs)
        mock_indexer.get_all_collections.return_value = [col_empty, col_bad_cnt, col_bad_qry, col_ok]
        mock_indexer._get_embedder.return_value = _FakeEmbedder()

        retriever = HybridRetriever(mock_indexer)
        results = retriever.retrieve("文档一", top_k=3, bm25_weight=0.4, vector_weight=0.6)

        assert len(results) == 3
        # d1 同时命中 bm25 与 vector，RRF 得分最高且保留 vector 字段
        assert results[0]["doc_id"] == "d1"
        assert results[0]["content"] == "Vector 版本文档一"
        assert results[0]["source"] == "a_vec.md"
        assert results[0]["page"] == 10
        assert results[0]["metadata"]["rrf_score"] > results[1]["metadata"]["rrf_score"]
        assert {r["doc_id"] for r in results} == {"d1", "d2", "d4"}

        # 空索引 / 空集合分支
        empty_indexer = MagicMock()
        empty_indexer.get_bm25.return_value = (None, [])
        empty_indexer.get_all_collections.return_value = []
        empty_retriever = HybridRetriever(empty_indexer)
        assert empty_retriever.retrieve("任意查询") == []
