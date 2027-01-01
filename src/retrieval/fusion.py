"""RRF（Reciprocal Rank Fusion）融合纯函数。

设计约束：
- **零项目内依赖**：本模块不 import 任何 `src.*` 模块，保证可被单测直接导入、
  不触发 config / qdrant / torch 等重型副作用。
- **纯函数**：无全局状态、不改写入参（不会往传入的 dict 里塞字段）。

融合公式：
    score(d) = Σ_path  weight[path] / (k + rank_path(d))
其中 rank 从 1 开始计数，k 默认 10（2026-12-27 本仓离线消融实测默认；原始论文经验值为 60）。

该公式与改造前内联在 qdrant_hybrid / hybrid_retriever 中的两份实现完全等价：
- qdrant_hybrid 旧式 `weight / (k + rank0 + 1)`，rank0 从 0 起 → 等于本式 rank 从 1 起；
- hybrid_retriever 旧式 `1.0 / (k + rank1)`，无权重 → 等于本式 weights 全取 1.0。
"""

import logging

# 仅用标准库 logging，不引入项目内 logging_config，保持"零项目内依赖"约束
_log = logging.getLogger(__name__)

DEFAULT_RRF_K = 10


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[dict]],
    weights: dict[str, float] | None = None,
    k: int = DEFAULT_RRF_K,
    id_key: str = "doc_id",
    normalize: bool = False,
) -> list[tuple[str, float, set[str]]]:
    """多路检索结果的 RRF 融合。

    Args:
        ranked_lists: {路径名: 已按相关性降序排好的文档列表}，
            例如 {"bm25": [...], "vector": [...]}。
            **dict 的插入顺序决定同分文档的先后**（与旧内联实现保持一致）。
        weights: {路径名: 权重}。缺省或缺 key 时该路权重取 1.0。
        k: RRF 平滑常数，默认 10（与 src.config.RRF_K 保持一致）。
        id_key: 文档 dict 中作为唯一标识的键名，默认 "doc_id"。
        normalize: 为 True 时除以理论满分 ``Σ weight_i / (k + 1)``，把分数归一化到 [0, 1]，
            便于与参考文献惩罚或下游阈值对齐；默认 False 以保持既有口径兼容。

    Returns:
        [(doc_id, rrf_score, 命中该文档的路径名集合), ...]，按 rrf_score 降序。
        同分时按「首次出现的先后」稳定排序。

    容错（均不抛异常）：
        - ranked_lists 为 None / 空 → 返回 []
        - 某一路为 None / 空列表 → 跳过该路
        - 条目不是 dict、缺 id_key、id 为 None 或空串 → 跳过该条目，
          但**仍占用 rank 序号**（其余条目保留其原始位次）
        - 同一路内重复 id → 只记首次出现的名次（标准 RRF 语义）
    """
    scores: dict[str, float] = {}
    hit_paths: dict[str, set[str]] = {}

    if not ranked_lists:
        return []

    for path_name, docs in ranked_lists.items():
        if not docs:
            continue

        weight = 1.0
        if weights:
            try:
                weight = float(weights.get(path_name, 1.0))
            except (TypeError, ValueError):
                weight = 1.0

        seen_in_path: set[str] = set()
        dropped = 0
        for position, doc in enumerate(docs, start=1):
            if not isinstance(doc, dict):
                dropped += 1
                continue
            doc_id = doc.get(id_key)
            if doc_id is None or doc_id == "":
                dropped += 1
                continue
            doc_id = str(doc_id)
            if doc_id in seen_in_path:
                continue
            seen_in_path.add(doc_id)

            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + position)
            hit_paths.setdefault(doc_id, set()).add(path_name)

        if dropped:
            # 被丢弃的条目**仍占用 rank 序号**（position 照常递增），
            # 静默丢弃会让该路名次整体后移、分数偏低且无从察觉。
            # 调用方应保证候选都带 id_key；这里出声提醒。
            _log.warning(
                "[RRF] 路径 %r 有 %d/%d 个候选缺少 %r 被跳过（仍占 rank 序号，"
                "会压低该路实际得分）",
                path_name,
                dropped,
                len(docs),
                id_key,
            )

    if normalize and scores:
        max_possible = 0.0
        for path_name, docs in ranked_lists.items():
            if not docs:
                continue
            weight = 1.0
            if weights:
                try:
                    weight = float(weights.get(path_name, 1.0))
                except (TypeError, ValueError):
                    weight = 1.0
            if weight > 0:
                max_possible += weight / (k + 1)
        if max_possible > 0:
            scores = {
                doc_id: min(1.0, score / max_possible)
                for doc_id, score in scores.items()
            }

    # sorted 是稳定排序：同分时保持 scores 的插入顺序，
    # 与旧实现 `sorted(rrf_scores.keys(), key=lambda x: -rrf_scores[x])` 逐位一致。
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    return [(doc_id, score, hit_paths[doc_id]) for doc_id, score in ordered]
