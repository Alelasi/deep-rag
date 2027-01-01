"""Qdrant 索引器 — 替代 ChromaDB Indexer

使用 Qdrant 向量数据库，索引持久化到磁盘，重启零损耗。

索引构建加固：
- 批量化 upsert（batch_size 可配置，默认 100），减少网络往返。
- 有界并发文件读取（ThreadPoolExecutor，max_workers 可配置，默认 4）；
  嵌入与写入保持单线程顺序执行（SentenceTransformer 模型本身非线程安全）。
- 持久化安全：本项目默认生产后端为 Qdrant（Server 模式）。如需本地向量库，请用
  Qdrant Server 模式或 ChromaDB 服务器模式 + HttpClient；严禁对已存在库路径创建
  chromadb.PersistentClient（会导致 HNSW 索引损坏）。

富格式与增量索引：
- 文件解析走 ``src.retrieval.parsers`` 注册表（pdf/docx/xlsx/pptx 等按依赖软降级），
  每个 ParsedBlock 单独分块，``file_page`` / ``section`` 正确继承到每个 chunk。
- payload 走 ``src.retrieval.chunk_schema.build_metadata``，
  ``page`` 语义**仍是 chunk 序号**（老库对齐），物理页放 ``file_page``。
- ``index_directory_ex`` 提供 skip / incremental / force 三态；
  ``index_directory`` 签名与 int 返回值保持不变（app.py、scripts/api.py 依赖）。
- ``proj_*`` 生产集合默认写保护，需 ``ALLOW_WRITE_PROJ=true`` 才放行。
"""

import hashlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import jieba

# langchain_text_splitters 导入期会拉 transformers → torch（+1.2GB 私有内存）；
# 查询路径不需要分块，改为属性惰性加载。

try:
    from src.logging_config import get_logger
except Exception:
    import logging

    def get_logger(name: str):
        return logging.getLogger(name)


logger = get_logger(__name__)

from . import chunk_schema
from .incremental import (
    IndexStats,
    file_fingerprint,
    is_write_protected,
    plan_orphan_deletions,
    scan_existing,
)
from .qdrant_retriever import get_qdrant_retriever

try:  # 读取集中配置，独立运行无项目上下文时回落默认常量
    from src import config as _config
except Exception:  # pragma: no cover - 脱离项目环境时
    _config = None


def _cfg(name: str, default):
    """读取 src.config 里的配置项，缺失时回落默认值。"""
    if _config is None:
        return default
    return getattr(_config, name, default)


# 纯文本基础格式（老行为集合，保持不变）
BASE_EXTS = {".md", ".txt", ".py", ".json", ".yaml", ".yml", ".html"}
# 兼容旧名：外部可能 `from ... import SUPPORTED_EXTS`
SUPPORTED_EXTS = BASE_EXTS

# 分块配置
CHUNK_SIZE = _cfg("CHUNK_SIZE", 500)
CHUNK_OVERLAP = _cfg("CHUNK_OVERLAP", 50)

# 索引构建加固默认值
DEFAULT_BATCH_SIZE = _cfg("INDEX_BATCH_SIZE", 100)  # 单批写入条数（减少网络往返）
DEFAULT_MAX_WORKERS = _cfg(
    "INDEX_MAX_WORKERS", 4
)  # 文件读取/分块的最大并发线程数（有界）
_MAX_RETRIES = 3  # 单批写入失败重试上限

# 短于该长度的文件不索引（保持原 `len(content) < 20` 行为）
_MIN_CONTENT_LEN = 20

# index_directory_ex 支持的三态
INDEX_MODES = ("skip", "incremental", "force")


def _token_length(text: str) -> int:
    """Token 长度估算"""
    try:
        import tiktoken

        encoder = tiktoken.get_encoding("cl100k_base")
        return len(encoder.encode(text))
    except Exception:
        cjk_count = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        ascii_count = len(text) - cjk_count
        return int(cjk_count * 1.5 + ascii_count * 0.25)


def _active_exts() -> Set[str]:
    """当前实际可索引的扩展名 = 基础纯文本 ∪ parsers 已注册格式。

    parsers 包不可用（或全部解析器缺依赖）时自动缩回 BASE_EXTS。
    """
    try:
        from src.retrieval import parsers

        return BASE_EXTS | parsers.supported_exts()
    except Exception:
        return BASE_EXTS


# 相邻小 block 的合并阈值（字符数）。
# 背景：解析器按文档结构产出 block（markdown 按标题、pptx 按幻灯片、xlsx 按 sheet），
# 而本文件对**每个 block 独立** split。若不先合并，一篇有 30 个短小标题的文档会
# 碎成 30 个几十字的微型 chunk —— 向量语义稀薄、BM25 词频失真，检索质量反而
# 劣于改造前"整文件一次 split"的行为。
# 合并放在分块层（而非解析层）：解析器保持忠实还原文档结构，且所有格式统一受益。
COALESCE_MIN_CHARS = int(os.getenv("COALESCE_MIN_CHARS", "400"))
_SECTION_SEP = " > "


def _common_section(a: str, b: str) -> str:
    """两个标题路径的公共前缀（合并后的 block 用它标注归属，避免张冠李戴）。"""
    if a == b:
        return a
    pa, pb = a.split(_SECTION_SEP), b.split(_SECTION_SEP)
    common: List[str] = []
    for x, y in zip(pa, pb):
        if x != y:
            break
        common.append(x)
    if common:
        return _SECTION_SEP.join(common)
    # 无公共祖先：退回较浅的那个，别让 section 变空串丢失定位信息
    return a if len(pa) <= len(pb) else b


def _coalesce_small_blocks(blocks: List[dict]) -> List[dict]:
    """合并相邻的过小 block，避免下游切出碎片 chunk。

    规则：
    - **只有相邻两块都偏小才合并**（累积块与待并入块都短于 COALESCE_MIN_CHARS）。
      本身够大的小节保持独立，从而保留它自己的 section —— 否则长小节会被吸进
      前面的碎片里，定位精度反降。
    - **file_page 不同的块绝不合并**：PDF 页 / xlsx sheet / pptx 幻灯片跨页合并
      会让物理定位失真。
    - 合并后的 section 取公共前缀。
    """
    if len(blocks) <= 1 or COALESCE_MIN_CHARS <= 0:
        return blocks

    merged: List[dict] = []
    for blk in blocks:
        text = blk.get("text") or ""
        if (
            merged
            and len(merged[-1].get("text") or "") < COALESCE_MIN_CHARS
            and len(text) < COALESCE_MIN_CHARS
            and merged[-1].get("file_page") == blk.get("file_page")
        ):
            prev = merged[-1]
            prev["text"] = f"{prev.get('text') or ''}\n\n{text}".strip()
            prev["section"] = _common_section(
                prev.get("section") or "", blk.get("section") or ""
            )
        else:
            merged.append(dict(blk))  # 拷贝，不就地改写解析器返回的数据
    return merged


class QdrantIndexer:
    """Qdrant 索引管理器"""

    def __init__(self, collection_name: str = "general_kb"):
        self.collection_name = collection_name
        self.retriever = get_qdrant_retriever(collection_name)
        self._embedder = None
        self._splitter_obj = None

    @property
    def _splitter(self):
        if self._splitter_obj is None:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            self._splitter_obj = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                separators=["\n## ", "\n### ", "\n\n", "\n", "。", ".", " "],
                length_function=_token_length,
            )
        return self._splitter_obj

    @_splitter.setter
    def _splitter(self, value):
        self._splitter_obj = value

    def _get_embedder(self):
        """获取嵌入器；EMBEDDING_BACKEND=http 时走远程服务，进程内不加载 torch。"""
        if self._embedder is None:
            if os.getenv("EMBEDDING_BACKEND", "local").strip().lower() == "http":
                from src.retrieval.http_embedder import HttpEmbedder

                self._embedder = HttpEmbedder()
            else:
                from src.config import DEVICE, EMBEDDING_MODEL
                from src.ui.model_cache import get_embedding_model

                self._embedder = get_embedding_model(EMBEDDING_MODEL, DEVICE)
        return self._embedder

    def is_already_indexed(self) -> bool:
        """检查是否已索引"""
        return self.retriever.is_ready()

    # ------------------------------------------------------------------
    # 集合与写保护
    # ------------------------------------------------------------------

    def _target_collection(self) -> str:
        """真实写入的 collection 名（别名已由 retriever 解析，如 general_kb -> proj_zhesi）。"""
        return getattr(self.retriever, "collection_name", self.collection_name)

    def _assert_writable(self, action: str) -> None:
        """写保护闸：proj_* 生产库未开闸时直接拒绝。"""
        target = self._target_collection()
        if is_write_protected(target):
            raise PermissionError(
                f"集合 {target} 处于写保护状态，拒绝执行 {action}。"
                f"该集合为 proj_* 生产库（线上合计 7.3GB），"
                f"确认无误后设置环境变量 ALLOW_WRITE_PROJ=true 才能写入。"
            )

    # ------------------------------------------------------------------
    # 解析与分块
    # ------------------------------------------------------------------

    def _parse_blocks(self, filepath: Path) -> List[dict]:
        """把文件解析成 block 列表。

        优先走 parsers 注册表；返回空且扩展名属于 BASE_EXTS 时，
        回落原始裸 ``open()`` 读取（保证纯文本路径行为完全不变）。
        """
        blocks: List[dict] = []
        try:
            from src.retrieval import parsers

            blocks = [dict(b) for b in parsers.parse_file(filepath)]
        except Exception as e:  # noqa: BLE001 - parsers 不可用不应中断索引
            logger.debug(
                f"[QdrantIndexer] parsers 不可用，回落纯文本读取 {filepath}: {e}"
            )

        if blocks:
            return blocks

        ext = filepath.suffix.lower()
        if ext not in BASE_EXTS:
            return []

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if not content.strip():
            return []
        return [{"text": content, "file_page": None, "section": "", "ext": ext}]

    def _read_file_chunks_ex(
        self, filepath: Path, base_path: Path
    ) -> Tuple[List[dict], bool]:
        """读取 + 解析 + 分块，返回 ``(chunks, ok)``。

        ``ok=False`` 表示该文件解析失败（供统计 errors 用）。
        线程安全：仅做 I/O 与无状态分块。
        """
        try:
            blocks = self._parse_blocks(filepath)
            if not blocks:
                return [], True

            total_len = sum(len(b.get("text") or "") for b in blocks)
            if total_len < _MIN_CONTENT_LEN:
                return [], True

            try:
                content_hash, mtime = file_fingerprint(filepath)
            except Exception as e:  # noqa: BLE001 - 指纹失败不影响本次写入
                logger.debug(f"[QdrantIndexer] 指纹计算失败 {filepath}: {e}")
                content_hash, mtime = "", 0.0

            source = str(filepath.relative_to(base_path))
            ext = filepath.suffix.lower()
            result: List[dict] = []
            i = 0  # 文件内全局 chunk 序号（跨 block 连续递增，doc_id 稳定性依赖它）

            for block in _coalesce_small_blocks(blocks):
                text = block.get("text") or ""
                if not text.strip():
                    continue
                for chunk in self._splitter.split_text(text):
                    # 用相对路径 source 生成稳定 doc_id，防止临时上传目录名不同导致重复向量
                    doc_id = hashlib.md5(
                        f"{source}:{i}".encode(), usedforsecurity=False
                    ).hexdigest()[:12]
                    result.append(
                        {
                            "doc_id": doc_id,
                            "content": chunk,
                            "source": source,
                            "page": i + 1,  # 语义 = chunk 序号，勿改
                            "chunk_index": i,
                            "file_page": block.get("file_page"),
                            "section": block.get("section") or "",
                            "ext": block.get("ext") or ext,
                            "content_hash": content_hash,
                            "mtime": mtime,
                        }
                    )
                    i += 1
            return result, True
        except Exception as e:
            logger.warning(f"[QdrantIndexer] 读取/分块失败，跳过 {filepath}: {e}")
            return [], False

    def _read_file_chunks(self, filepath: Path, base_path: Path) -> List[dict]:
        """读取单个文件并分块（线程安全：仅做 I/O 与无状态分块）。"""
        chunks, _ok = self._read_file_chunks_ex(filepath, base_path)
        return chunks

    _DENY_FILENAMES = frozenset(
        {
            "users.json",
            "chat_history.json",
            "runtime_llm.json",
            "feedback_log.json",
            "test_rag_results.json",
        }
    )
    _DENY_DIR_PARTS = frozenset({"history", "cache", "__pycache__", ".git"})

    def _list_files(self, path: Path) -> List[Path]:
        """列出目录下所有可索引文件（跳过隐藏文件、Office 锁文件与运行期敏感 JSON/缓存目录）。"""
        exts = _active_exts()
        out: List[Path] = []
        for fp in sorted(path.rglob("*")):
            if not fp.is_file():
                continue
            if fp.suffix.lower() not in exts:
                continue
            if fp.name.startswith(".") or fp.name.startswith("~$"):
                continue
            if fp.name.lower() in self._DENY_FILENAMES:
                continue
            try:
                rel_parts = {p.lower() for p in fp.relative_to(path).parts[:-1]}
            except ValueError:
                rel_parts = {p.lower() for p in fp.parts[:-1]}
            if rel_parts & self._DENY_DIR_PARTS:
                continue
            out.append(fp)
        return out

    def _collect_chunks_ex(
        self, files: List[Path], base_path: Path, max_workers: int
    ) -> Tuple[List[dict], int]:
        """并发解析给定文件列表，返回 ``(chunks, error_files)``。"""
        all_chunks: List[dict] = []
        errors = 0
        if max_workers and max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                results = ex.map(
                    lambda fp: self._read_file_chunks_ex(fp, base_path), files
                )
                for chunks, ok in results:
                    all_chunks.extend(chunks)
                    if not ok:
                        errors += 1
        else:
            for fp in files:
                chunks, ok = self._read_file_chunks_ex(fp, base_path)
                all_chunks.extend(chunks)
                if not ok:
                    errors += 1
        return all_chunks, errors

    def _collect_chunks(self, path: Path, max_workers: int) -> List[dict]:
        """遍历目录收集所有分块；max_workers>1 时有界并发读取文件。"""
        chunks, _errors = self._collect_chunks_ex(
            self._list_files(path), path, max_workers
        )
        return chunks

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def _add_chunks(self, chunks: List[dict], batch_size: int) -> int:
        """按批次写入分块到 Qdrant，单批失败按 _MAX_RETRIES 重试。

        嵌入与写入保持单线程顺序执行（SentenceTransformer 非线程安全）。
        metadata 统一走 chunk_schema.build_metadata（含 file_page / heading_path 等）。
        返回成功写入的块数。
        """
        total = len(chunks)
        added = 0
        project = self._target_collection()
        embedder = self._get_embedder()
        # 入库前脱敏：面经与人事文档里常有第三方手机号、身份证号，
        # 存进向量库就等于随时可能被问答原文引用出来。INDEX_PII_REDACT=false 可关。
        scrub = os.getenv("INDEX_PII_REDACT", "true").lower() != "false"
        _redact = None
        if scrub:
            from src.observability.pii import redact_text as _redact
        for i in range(0, total, batch_size):
            batch = chunks[i : i + batch_size]
            texts = [
                (
                    _redact(str(c.get("content") or ""))
                    if _redact
                    else str(c.get("content") or "")
                )
                or "（空片段）"
                for c in batch
            ]
            # 借鉴 WeKnora EmbeddingContent 分离思路：嵌入前注入章节面包屑提升语义召回，payload 仍存干净正文
            embed_texts = []
            for c, clean_txt in zip(batch, texts):
                sec = str(c.get("section") or "").strip()
                if sec:
                    embed_texts.append(f"[{sec}]\n{clean_txt}")
                else:
                    embed_texts.append(clean_txt)
            try:
                embeddings = embedder.encode(embed_texts).tolist()
            except Exception as e:
                logger.error(
                    f"[QdrantIndexer] 批次嵌入失败（跳过 {len(batch)} 块）: {e}"
                )
                raise
            metadatas = [
                chunk_schema.build_metadata(
                    source=c["source"],
                    page=c["page"],
                    chunk_index=c.get("chunk_index", c["page"] - 1),
                    project=project,
                    content_hash=c.get("content_hash", ""),
                    mtime=c.get("mtime", 0.0),
                    heading_path=c.get("section", ""),
                    file_page=c.get("file_page"),
                    ext=c.get("ext", ""),
                )
                for c in batch
            ]
            for attempt in range(1, _MAX_RETRIES + 1):
                try:
                    self.retriever.add_documents(
                        documents=texts,
                        embeddings=embeddings,
                        metadatas=metadatas,
                        ids=[c["doc_id"] for c in batch],
                    )
                    added += len(batch)
                    break
                except Exception as e:
                    if attempt >= _MAX_RETRIES:
                        logger.error(
                            f"[QdrantIndexer] 批次写入失败，重试耗尽，已写 {added}/{total}: {e}"
                        )
                        raise
                    logger.warning(
                        f"[QdrantIndexer] 批次写入失败，第 {attempt} 次重试: {e}"
                    )
                    time.sleep(min(2**attempt, 10))
            logger.info(
                f"[QdrantIndexer] 已提交 {min(i + batch_size, total)}/{total} 块"
            )

            # 自适应限速：DEEPRAG_THROTTLE=auto 时按键鼠空闲、CPU、GPU 温度决定歇多久
            try:
                from src.utils.adaptive_throttle import throttle_delay

                delay, why = throttle_delay()
                if delay > 0:
                    if i % (batch_size * 40) == 0:
                        logger.info(f"[QdrantIndexer] 限速 {delay:.2f}s（{why}）")
                    time.sleep(delay)
            except Exception as exc:
                logger.debug("[QdrantIndexer] 自适应限速模块不可用，跳过: %s", exc)
        return added

    def _delete_points(self, point_ids: List) -> int:
        """按 point id 批量删除；失败只 log 不抛（清理是尽力而为）。"""
        ids = [pid for pid in point_ids if pid is not None]
        if not ids:
            return 0
        client = getattr(self.retriever, "client", None)
        if client is None:
            return 0
        collection = self._target_collection()
        deleted = 0
        for i in range(0, len(ids), 100):
            batch = ids[i : i + 100]
            try:
                try:
                    from qdrant_client.models import PointIdsList

                    selector = PointIdsList(points=batch)
                except Exception:  # noqa: BLE001 - 老版本客户端直接收 list
                    selector = batch
                client.delete(collection_name=collection, points_selector=selector)
                deleted += len(batch)
            except Exception as e:  # noqa: BLE001
                logger.error(f"[QdrantIndexer] 删除 {len(batch)} 个点失败: {e}")
        return deleted

    # ------------------------------------------------------------------
    # 三态索引
    # ------------------------------------------------------------------

    def index_directory_ex(
        self,
        dir_path: str,
        *,
        mode: str = "skip",
        prune: bool = False,
        batch_size: Optional[int] = None,
        max_workers: Optional[int] = None,
    ) -> IndexStats:
        """三态索引目录，返回详细统计。

        Args:
            dir_path: 待索引目录。
            mode:
                - ``"skip"``（默认）：**完全等价历史行为** —— 集合已有数据就整体跳过。
                - ``"incremental"``：按 md5 指纹逐文件比对，未变文件不读不解析不嵌入；
                  变化文件重新 upsert；并清理该文件改短后残留的孤儿块。
                - ``"force"``：跳过「已索引」早退，全量重新 upsert 覆盖
                  （**绝不 delete_collection**）。
            prune: 清理「库里有、磁盘上已删」的文件向量。
                需**三重开关**同时满足：prune=True 且 config.INDEX_PRUNE_DELETED
                且集合不处于写保护。
            batch_size: 单批写入条数，默认取 config.INDEX_BATCH_SIZE。
            max_workers: 解析并发线程数，默认取 config.INDEX_MAX_WORKERS。

        Returns:
            IndexStats。

        Raises:
            PermissionError: 集合写保护（proj_* 且 ALLOW_WRITE_PROJ != true）
                且本次是写操作（incremental / force / prune）。
            ValueError: mode 非法。
            FileNotFoundError: 目录不存在。

        Note:
            incremental 模式下 BM25 只覆盖**本次变化的文件**（未变文件不再读盘），
            与全量重建的语料范围不同。
        """
        mode = (mode or "skip").strip().lower()
        if mode not in INDEX_MODES:
            raise ValueError(f"未知 mode={mode!r}，可选 {INDEX_MODES}")

        batch_size = int(batch_size or DEFAULT_BATCH_SIZE)
        max_workers = int(DEFAULT_MAX_WORKERS if max_workers is None else max_workers)

        path = Path(dir_path)
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        # 写保护闸：incremental / force / prune 都是写操作
        if mode in ("incremental", "force") or prune:
            self._assert_writable(f"mode={mode}, prune={prune}")

        stats = IndexStats()

        if mode == "skip":
            if self.is_already_indexed():
                count = self.retriever.count()
                logger.info(f"[QdrantIndexer] 已有 {count} 条记录，跳过索引")
                return stats
            # 刻意不对 skip 设硬闸：这是旧 index_directory() 的等价行为，
            # 加闸会破坏 scripts/api.py 与 app.py 的既有「首次建库」流程。
            # 但空的 proj_* 集合仍会被写入，属唯一未受闸保护的写路径 —— 留审计日志。
            if is_write_protected(self._target_collection()):
                logger.warning(
                    "[QdrantIndexer] 注意：正在向写保护集合 %s 首次写入"
                    "（集合当前为空，mode=skip 沿用历史行为不拦截）。"
                    "如需完全禁止，请改用 mode='force' 触发 PermissionError 校验。",
                    self._target_collection(),
                )
            return self._run_full(path, stats, batch_size, max_workers, mode="skip")

        if mode == "force":
            logger.warning(
                f"[QdrantIndexer] force 模式：全量覆盖写入 {self._target_collection()}（不删集合）"
            )
            stats = self._run_full(path, stats, batch_size, max_workers, mode="force")
            if prune:
                self._run_prune(path, stats)
            return stats

        # mode == "incremental"
        stats = self._run_incremental(path, stats, batch_size, max_workers)
        if prune:
            self._run_prune(path, stats)
        return stats

    def _run_full(
        self,
        path: Path,
        stats: IndexStats,
        batch_size: int,
        max_workers: int,
        mode: str,
    ) -> IndexStats:
        """全量解析 + 写入（skip 首次索引 / force 覆盖共用）。"""
        logger.info(
            f"[QdrantIndexer] 开始索引目录 {path} "
            f"(mode={mode}, batch={batch_size}, workers={max_workers})"
        )
        # 必须在写入**之前**取，否则写完再查恒为 True
        had_data = self._collection_had_data() if mode == "force" else False
        files = self._list_files(path)
        stats.files = len(files)

        all_chunks, errors = self._collect_chunks_ex(files, path, max_workers)
        stats.errors += errors

        if not all_chunks:
            logger.info(f"[QdrantIndexer] 目录 {path} 无可用分块，跳过")
            return stats

        written = self._add_chunks(all_chunks, batch_size)
        # force 覆盖已有数据记为 updated，首次索引记为 added
        if had_data:
            stats.updated += written
        else:
            stats.added += written

        self._build_bm25(all_chunks)
        try:
            from src.retrieval.cache import invalidate_collection

            invalidate_collection(self._target_collection())
        except Exception as e:
            logger.debug("[QdrantIndexer] 缓存失效通知失败: %s", e)
        logger.info(f"[QdrantIndexer] 索引完成: {written} 块")
        return stats

    def _collection_had_data(self) -> bool:
        """集合当前是否已有数据（force 模式区分 added/updated 用）。"""
        try:
            return self.retriever.count() > 0
        except Exception:  # noqa: BLE001
            return False

    def _run_incremental(
        self, path: Path, stats: IndexStats, batch_size: int, max_workers: int
    ) -> IndexStats:
        """真增量：指纹未变的文件完全不读盘、不解析、不嵌入。"""
        collection = self._target_collection()
        logger.info(f"[QdrantIndexer] 增量索引 {path} -> {collection}")

        existing = scan_existing(getattr(self.retriever, "client", None), collection)
        files = self._list_files(path)
        stats.files = len(files)

        changed: List[Path] = []
        new_sources: Set[str] = set()

        for fp in files:
            try:
                source = str(fp.relative_to(path))
            except ValueError:
                continue

            try:
                content_hash, _mtime = file_fingerprint(fp)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[QdrantIndexer] 指纹计算失败，跳过 {fp}: {e}")
                stats.errors += 1
                continue

            entry = existing.get(source)
            if (
                entry
                and entry.get("content_hash")
                and entry["content_hash"] == content_hash
            ):
                stats.skipped += len(entry.get("doc_ids") or ())
                continue

            if entry is None:
                new_sources.add(source)
            changed.append(fp)

        if not changed:
            logger.info(
                f"[QdrantIndexer] 增量索引：{stats.files} 个文件全部未变化，跳过 {stats.skipped} 块"
            )
            return stats

        logger.info(
            f"[QdrantIndexer] 增量索引：{len(changed)}/{stats.files} 个文件需要重建"
        )
        all_chunks, errors = self._collect_chunks_ex(changed, path, max_workers)
        stats.errors += errors

        # 先计算待清理的孤儿点，但延后到新块全部写入成功后再删除，防止写失败造成数据丢失
        counts: Dict[str, int] = {}
        for c in all_chunks:
            counts[c["source"]] = counts.get(c["source"], 0) + 1
        orphan_point_ids: List = []
        for source, entry in existing.items():
            if source not in counts:
                continue
            orphan_docs = plan_orphan_deletions(source, counts[source], existing)
            if not orphan_docs:
                continue
            id_map = entry.get("point_id_by_doc") or {}
            logger.info(
                f"[QdrantIndexer] 计划清理孤儿块 {source}: {len(orphan_docs)} 块"
                f"（新块数 {counts[source]}）"
            )
            orphan_point_ids.extend(id_map.get(d) for d in orphan_docs)

        if all_chunks:
            new_point_ids = [
                int(
                    hashlib.md5(
                        str(c["doc_id"]).encode(), usedforsecurity=False
                    ).hexdigest()[:15],
                    16,
                )
                for c in all_chunks
                if c.get("source") in new_sources and c.get("doc_id")
            ]
            try:
                self._add_chunks(all_chunks, batch_size)
            except Exception as exc:
                if new_point_ids:
                    logger.warning(
                        "[QdrantIndexer] 增量写入失败，回滚 %d 个新增分块: %s",
                        len(new_point_ids),
                        exc,
                    )
                    self._delete_points(new_point_ids)
                raise

        if orphan_point_ids:
            stats.deleted += self._delete_points(orphan_point_ids)

        if not all_chunks:
            logger.info("[QdrantIndexer] 增量索引：变化文件未产出可用分块")
            return stats

        written_by_source: Dict[str, int] = counts
        for source, n in written_by_source.items():
            if source in new_sources:
                stats.added += n
            else:
                stats.updated += n

        # 注意：BM25 语料只覆盖本次变化的文件（未变文件按设计不再读盘）
        self._build_bm25(all_chunks)
        try:
            from src.retrieval.cache import invalidate_collection

            invalidate_collection(collection)
        except Exception as e:
            logger.debug("[QdrantIndexer] 缓存失效通知失败: %s", e)
        logger.info(
            f"[QdrantIndexer] 增量索引完成: added={stats.added} updated={stats.updated} "
            f"skipped={stats.skipped} deleted={stats.deleted}"
        )
        return stats

    def _run_prune(self, path: Path, stats: IndexStats) -> IndexStats:
        """清理磁盘上已删除文件的残留向量（三重开关全满足才执行）。"""
        collection = self._target_collection()
        if not bool(_cfg("INDEX_PRUNE_DELETED", False)):
            logger.info(
                "[QdrantIndexer] prune 已请求，但 config.INDEX_PRUNE_DELETED=False，跳过"
            )
            return stats
        if is_write_protected(collection):
            logger.warning(
                f"[QdrantIndexer] prune 已请求，但集合 {collection} 写保护，跳过"
            )
            return stats

        # 磁盘现存文件（无状态重算，避免跨次运行的脏状态）
        seen = {str(fp.relative_to(path)) for fp in self._list_files(path)}
        existing = scan_existing(getattr(self.retriever, "client", None), collection)
        gone = [s for s in existing if s not in seen]
        if not gone:
            logger.info("[QdrantIndexer] prune：无已删除文件残留")
            return stats

        # 执行前必须打印完整待删列表（不可逆操作的审计线索）
        logger.warning(
            f"[QdrantIndexer] prune 即将删除 {len(gone)} 个已删文件的向量，"
            f"集合={collection}，完整列表: {gone}"
        )
        point_ids: List = []
        for source in gone:
            id_map = existing[source].get("point_id_by_doc") or {}
            point_ids.extend(id_map.values())
        stats.deleted += self._delete_points(point_ids)
        logger.warning(f"[QdrantIndexer] prune 完成，共删除 {stats.deleted} 个点")
        return stats

    def index_texts(
        self,
        texts: List[dict],
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """索引一段内存文本列表（无需文件）。

        便于测试与小程序直接灌入若干文档。签名与 ``index_directory`` 对齐：
        入参为 ``[{"content": str, "metadata": {"source": ...}}, ...]``，
        返回成功写入的块数。

        Args:
            texts: 文本列表，每项需含 ``content``，可选 ``metadata``/``source``。
            batch_size: 单批写入条数。

        Returns:
            成功写入的块数。
        """
        self._assert_writable("index_texts")
        chunks: List[dict] = []
        for idx, item in enumerate(texts):
            content = item.get("content") or item.get("text") or ""
            if not content.strip():
                continue
            meta = item.get("metadata") or {}
            source = meta.get("source") or item.get("source") or f"text#{idx}"
            ext = meta.get("ext") or ".txt"
            for j, chunk in enumerate(self._splitter.split_text(content)):
                doc_id = hashlib.md5(
                    f"{source}:{idx}:{j}".encode(), usedforsecurity=False
                ).hexdigest()[:12]
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "content": chunk,
                        "source": source,
                        "page": j + 1,
                        "chunk_index": j,
                        "file_page": None,
                        "section": "",
                        "ext": ext,
                        "content_hash": "",
                        "mtime": 0.0,
                    }
                )
        if not chunks:
            return 0
        return self._add_chunks(chunks, batch_size)

    def index_directory(
        self,
        dir_path: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_workers: int = DEFAULT_MAX_WORKERS,
    ) -> int:
        """索引整个目录

        **签名与 int 返回值是对外契约**（app.py、scripts/api.py:335、src/graph.py
        都按 int 消费），内部转调 ``index_directory_ex(mode="skip")``。

        Args:
            dir_path: 待索引目录。
            batch_size: 单批写入条数（默认 100）。
            max_workers: 文件读取/分块的最大并发线程数（默认 4，有界）。

        Returns:
            成功写入的块数（added + updated）。
        """
        stats = self.index_directory_ex(
            dir_path,
            mode="skip",
            prune=False,
            batch_size=batch_size,
            max_workers=max_workers,
        )
        return int(stats.added + stats.updated)

    def get_collection(self):
        """返回检索器（兼容旧接口）"""
        return self.retriever

    def get_all_collections(self):
        """返回所有集合（Qdrant 只有一个集合，兼容旧接口）"""
        return [self.retriever]

    def get_bm25(self):
        """返回 BM25 索引（需要先调用 index_directory）"""
        return getattr(self, "_bm25", None), getattr(self, "_bm25_docs", [])

    def _build_bm25(self, chunks: List[dict]) -> None:
        """构建 BM25 索引"""
        from rank_bm25 import BM25Okapi

        self._bm25_docs = chunks
        corpus = [list(jieba.cut(c["content"])) for c in chunks]
        self._bm25 = BM25Okapi(corpus)


# 全局索引器缓存
_indexers = {}


def get_qdrant_indexer(collection_name: str = "general_kb") -> QdrantIndexer:
    """获取 Qdrant 索引器"""
    if collection_name not in _indexers:
        _indexers[collection_name] = QdrantIndexer(collection_name)
    return _indexers[collection_name]
