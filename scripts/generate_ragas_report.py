"""RAGAS评测报告生成器 — 生成完整的评测报告

⚠️ 本脚本会**清空并重建** `test_kb` 集合（见下方 indexer.clear()）：
    它把 data/sample_docs 索引进一个专用测试集合，跑完 RAGAS 四项指标
    （Context Recall / Faithfulness / Context Precision / RAGAS Score）
    后落盘成报告。

    因为用的是 `test_kb` 这个专用名字、且数据源是固定的 sample_docs，
    所以正常使用不会碰坏正式知识库。但**改动集合名时要格外小心**——
    清空动作会连带删掉那个集合里的全部数据。

⚠️ 口径提醒：RAGAS 得分对**样本量**和**语言**都很敏感。本脚本用的是
    很小的样例集（历史报告只有 5 题），其中 Answer Relevancy 一项曾因
    英文分词器对中文失效而被判 0（后改用 jieba/bigram 才修好）。
    所以这份报告的数字**只能当历史存档看**，不能当作通用能力分数对外引用。
"""
import sys
from pathlib import Path
PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

# 注意：这里从 src.graph 取 query / get_indexer —— src/graph.py 是薄转发层，
# 真正的实现在 src/pipeline/ 与 src/rag/ 下。转发层只保证公开符号集合不变，
# 所以本脚本无需随重构改动。
from src.evaluation.ragas_evaluator import RAGASEvaluator
from src.graph import query, get_indexer
from src.retrieval.indexer import Indexer
import json
from datetime import datetime

DOCS_DIR = str(Path(PROJECT_ROOT) / "data/sample_docs")


def generate_evaluation_report():
    """生成完整的RAGAS评测报告"""
    print("\n" + "="*60)
    print("📊 DeepRAG RAGAS评测报告生成器")
    print("="*60 + "\n")

    # 1. 索引文档
    # ⚠️ clear() 会**清空 test_kb 集合**。之所以安全，是因为这里用的是
    # "test_kb" 这个专用名字（不是生产库名），且数据源固定为 sample_docs。
    # 若把集合名改成任何正式库，这一步就会变成破坏性操作——改名前务必确认。
    print("步骤1: 索引文档...")
    indexer = Indexer("test_kb")
    indexer.clear()
    count = indexer.index_directory(DOCS_DIR)
    print(f"  ✅ 已索引 {count} 个文档块\n")

    # 2. 准备测试用例
    # 题集**硬编码在本函数内**，且只有几道题（含 INTJ 主导功能、恐贪指数等）。
    # 样量这么小是历史原因：RAGAS 每跑一题都要多次调用 LLM，成本高。
    # 也正因如此，报告里的分数只能当存档参考，不能当通用能力指标。
    print("步骤2: 准备测试用例...")
    test_questions = [
        "INTJ的主导功能是什么？",
        "什么是恐贪指数？",
        "九型5号的核心恐惧是什么？",
        "INTJ和ENFP的关系如何？",
        "如何使用RSI指标判断市场情绪？",
    ]
    print(f"  ✅ 准备了 {len(test_questions)} 个测试问题\n")

    # 3. 运行查询并评估
    print("步骤3: 运行查询并评估...")
    evaluator = RAGASEvaluator()
    test_cases = []

    for i, question in enumerate(test_questions, 1):
        print(f"  [{i}/{len(test_questions)}] 查询: {question}")

        # 运行查询
        state = query(question, "test_kb")

        # 准备评测数据
        test_case = {
            "question": question,
            "answer": state.get("answer", ""),
            "contexts": state.get("graded_docs", []),
            "hallucination_score": state.get("hallucination_score", 0),
            "retry_count": state.get("retry_count", 0),
            "relevant_count": state.get("relevant_count", 0),
            "citations": state.get("citations", []),
        }
        test_cases.append(test_case)

    print(f"  ✅ 完成所有查询\n")

    # 4. 批量评估
    print("步骤4: 批量RAGAS评估...")
    result = evaluator.evaluate_batch(test_cases)
    print("  ✅ 评估完成\n")

    # 5. 生成报告
    print("步骤5: 生成评测报告...")

    # 打印报告
    evaluator.print_report(result)

    # 保存详细结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(PROJECT_ROOT) / "evaluation_reports"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / f"ragas_report_{timestamp}.json"

    # 准备完整报告数据
    report_data = {
        "timestamp": timestamp,
        "test_info": {
            "total_questions": len(test_questions),
            "knowledge_base": "test_kb",
            "indexed_chunks": count,
        },
        "average_metrics": result["average_metrics"],
        "individual_results": result["individual_results"],
        "summary": {
            "best_score": max(r["ragas_score"] for r in result["individual_results"]),
            "worst_score": min(r["ragas_score"] for r in result["individual_results"]),
            "avg_retry_count": sum(tc["retry_count"] for tc in test_cases) / len(test_cases),
            "avg_relevant_docs": sum(tc["relevant_count"] for tc in test_cases) / len(test_cases),
        }
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    print(f"  ✅ 详细报告已保存到: {output_file}\n")

    # 6. 生成Markdown报告
    md_file = output_dir / f"ragas_report_{timestamp}.md"
    generate_markdown_report(report_data, md_file)
    print(f"  ✅ Markdown报告已保存到: {md_file}\n")

    print("="*60)
    print("✅ 评测报告生成完成！")
    print("="*60 + "\n")

    return report_data


def generate_markdown_report(data: dict, output_file: Path):
    """把评测结果渲染成 Markdown 报告并写入 output_file。

    报告里会带上"测试问题数"与"知识库"两项，这是**刻意的**：
    RAGAS 分数离开样本规模就没有意义，把规模写进报告能让读的人
    自己判断这个数字有多少参考价值（本题集很小）。
    """

    md_content = f"""# DeepRAG RAGAS评测报告

**生成时间**: {data['timestamp']}

---

## 📊 测试概况

- **测试问题数**: {data['test_info']['total_questions']}
- **知识库**: {data['test_info']['knowledge_base']}
- **索引文档块数**: {data['test_info']['indexed_chunks']}

---

## 🎯 平均指标

| 指标 | 得分 | 说明 |
|------|------|------|
| Answer Relevancy (答案相关性) | {data['average_metrics']['answer_relevancy']:.3f} | 答案是否直接回答问题 |
| Context Precision (上下文精确度) | {data['average_metrics']['context_precision']:.3f} | 检索文档的相关性 |
| Context Recall (上下文召回率) | {data['average_metrics']['context_recall']:.3f} | 是否包含所需信息 |
| Faithfulness (忠实度) | {data['average_metrics']['faithfulness']:.3f} | 答案是否忠实于上下文 |
| **RAGAS Score (综合得分)** | **{data['average_metrics']['ragas_score']:.3f}** | **4个指标的平均值** |

---

## 📈 性能统计

- **最高得分**: {data['summary']['best_score']:.3f}
- **最低得分**: {data['summary']['worst_score']:.3f}
- **平均重试次数**: {data['summary']['avg_retry_count']:.2f}
- **平均相关文档数**: {data['summary']['avg_relevant_docs']:.2f}

---

## 📝 各问题详情

"""

    for i, result in enumerate(data['individual_results'], 1):
        md_content += f"""
### {i}. {result['question']}

**RAGAS Score**: {result['ragas_score']:.3f}

| 指标 | 得分 |
|------|------|
| Answer Relevancy | {result['answer_relevancy']:.3f} |
| Context Precision | {result['context_precision']:.3f} |
| Context Recall | {result['context_recall']:.3f} |
| Faithfulness | {result['faithfulness']:.3f} |

---
"""

    md_content += """
## 🔍 评分标准

### Answer Relevancy (答案相关性)
- **1.0**: 完全回答问题，无冗余信息
- **0.7-0.9**: 回答了问题，但有少量冗余
- **0.4-0.6**: 部分回答，有较多无关内容
- **0.0-0.3**: 基本没回答问题

### Context Precision (上下文精确度)
- **1.0**: 所有检索到的文档都相关
- **0.7-0.9**: 大部分文档相关
- **0.4-0.6**: 一半文档相关
- **0.0-0.3**: 大部分文档不相关

### Context Recall (上下文召回率)
- **1.0**: 包含所有必要信息
- **0.7-0.9**: 包含大部分必要信息
- **0.4-0.6**: 包含部分必要信息
- **0.0-0.3**: 缺少关键信息

### Faithfulness (忠实度)
- **1.0**: 完全基于上下文，无幻觉
- **0.7-0.9**: 基本忠实，有轻微推断
- **0.4-0.6**: 有明显的无根据推断
- **0.0-0.3**: 大量幻觉内容

---

## 📚 关于RAGAS

RAGAS (Retrieval Augmented Generation Assessment) 是专门用于评估RAG系统的框架，通过4个核心指标全面评估检索和生成质量。

**项目地址**: https://github.com/explodinggradients/ragas

---

*本报告由 DeepRAG 自动生成*
"""

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(md_content)


if __name__ == "__main__":
    generate_evaluation_report()
