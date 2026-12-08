# 全电脑动态索引 · 双层检索设计（判词42 EXEC④）

> 定位：给 deep-rag 补「全电脑检索」这一层。现有 RAG 只管**内容层**（把文档切块嵌入、按语义召回），但不知道某份文件在哪、什么时候改过。文件名层补这个缺口。两台引擎分工，不互相替代。
> 归属：全电脑动态索引（Everything 层）归 deep-rag（项目根 `D:/文档/ai提问相关/工作/deep-rag/`），台账 LEDGER §判词42 段 407 行已转出，助理窗不再持有。

## 一、两层各管什么

| 层 | 引擎 | 回答的问题 | 数据 | 更新方式 |
|---|---|---|---|---|
| 文件名层 | Everything `es.exe`（读现成 NTFS 索引） | 找在哪：路径、文件名、扩展名、改动时间 | 全卷文件元数据，不读正文 | USN 日志实时增量，不重建索引 |
| 内容层 | KB（`全局/kb/knowledge.db` + `kb_build.py`） | 讲什么：语义/关键词召回正文块 | 400 字切块 + bge-small-zh 向量 + FTS5 | 按 path 主键 + mtime/size 短路，变了才重算 |

一次查询先过文件名层圈定候选文件，再让内容层在这批文件里做语义召回。文件名层把「全电脑」收窄成「相关文件集」，内容层只对这批做重活，省掉全库向量扫描。

## 二、出口怎么打通的（判词42 EXEC① · 一手实盘）

Everything 服务以 LocalSystem 跑在 session 0（PID 7504），只有服务没有交互会话的 IPC 窗口，`es.exe` 单连服务会报 Error 8 "Everything IPC window not found"。方案 A 是**在用户会话再起一个 `Everything.exe` 客户端**，由它提供 IPC 窗口。

本轮接手时，用户态客户端已经在跑（PID 12608，session 1），没有再启动第二个实例——重复 `-startup` 会抢窗口焦点、还可能制造第二实例名，与防呆点冲突。出口是否通，用下面两条判，不靠「进程在不在」：

- `es.exe -n 5 file:es.exe` 正常列出结果，无 Error 8；
- `es.exe -get-result-count ext:md` 出数（实测 159,910）。

两条都过，出口是通的。

## 三、编码边界（最容易误判成「没通」的地方）

`es.exe` 是 ANSI/GBK 程序（源码 `cli.c` 里 `GetCommandLine` + `WideCharToMultiByte`）。从 Git Bash 直接调，中文路径走 UTF-8 argv，会被按 GBK 解错，`path:D:\文档` 之类恒返回 0。这不是出口没通，是传参编码不对。

两种正确调法：

1. **Python `subprocess` 走 CreateProcessW 宽字符**（本次采用）：中文路径能精确命中，`path:D:\文档\ai提问相关` 实测 1,539,730。
2. 或用纯 ASCII 锚点（`file:xxx` / `ext:md`）判通，避开中文。

还有一条脚本写法要记：多个搜索词必须**分开 argv** 传（`['-get-result-count','ext:md;txt','path:D:\\...']`）；拼成一个带空格的字符串会被当精确短语，返回 0。

## 四、动态性怎么验（判词42 EXEC③）

「动态索引」的本体是 USN 实时增量，不是重建索引。EXEC 原令 `es.exe -n 5 dm:last5min` 返回 0，原因是这个时间函数没有近 5 分钟改动的文件（或语法不成立），`dm:today` 同期实测 19,170，说明索引在记录改动。

更硬的验证用探针：在 `工作/temp/` 新建一个文件，`es.exe -n 5 file:<探针名>` 立刻命中；删掉后 `get-result-count` 归 0。新建即见、删除即消，USN 增量确认成立。这一步不碰 Everything 服务配置、不触碰 7890 端口、不重装。

## 五、清点尺子（判词42 EXEC② · 判词43 纠错后口径）

清点有两把尺子，各记一行，不互相推翻：os.walk 数文档层、es 复核并补上全量数。判词43 本机核验确认 os.walk 未漏扫（异常 0、282 字符长路径可读），MAX_PATH 断链归因不成立，判词32 记录与 1GB 预算维持有效。详细读数与预算口径见 `全局/kb/inventory.md`，这里只列接口约定：

- es 全量数（D:\文档\ai提问相关，全部文件）：1,539,730；es 文档层数（16 类扩展名）：140,304。两行分列，前者含代码/数据文件、后者是进内容层的文档层。
- os.walk 文档层定案 176,339 / 116.76GB / ≈55 万块，判词32 的 1GB 预算按文档层口径维持有效。
- 排除清单（不进内容层）：`node_modules / .git / dist / build / __pycache__ / .venv / target`。
- 1,466,646/330GB 是截图二手数，按 LG9 不进承重结论；「176,339 vs 146 万差 8 倍」是文档层/全量的口径错配，不是漏扫。真实 KB 体积仍待全量构建时按 `PRAGMA` 实测，与尺子更换无关。

## 六、接口草案（待实现，本轮只落设计）

```
filename_layer(query) -> [绝对路径]      # es.exe 子进程，宽字符 argv，USN 实时
    ↓ 路径集合过滤（排除清单 + mtime/size 短路）
content_layer(query, paths) -> [chunk]   # 现役 KB，向量 + FTS5 + RRF
    ↓
doc_grader / 生成                        # 接回现有 Corrective RAG 链路
```

约束：es 只做子进程调用、不改 Everything 服务配置；内容层不并发写 `knowledge.db`（CLAUDE.md 已记 ChromaDB/并发写会损坏索引）；文件名层不缓存全量清单，靠 USN 保持新鲜。

## 七、本轮不做

- 不启动第二个 Everything 客户端（已在跑）。
- 不改 `kb_build.py` 代码（EXEC② 只做 es 计数验证与两行分列、判词32 预算维持有效，改代码属后续实现）。
- 不接鼠标回放器（判词42 EXEC⑤，次优先，①–④ 收口后单独开工）。
- 不碰 CC / cc-switch、7890 Clash 端口、助理窗文件。
