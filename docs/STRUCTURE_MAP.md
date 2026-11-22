# deep-rag 项目结构图（2026-11-22）


```
deep-rag/
├── benchmark_chroma/  (0 py, 0 md)
│   ├── 91ae1203-bb7c-4c99-9d14-c3cb5dc67a77/  (0 py, 0 md)
│   │   ├── data_level0.bin  [-行]
│   │   ├── header.bin  [-行]
│   │   ├── index_metadata.pickle  [-行]
│   │   ├── length.bin  [-行]
│   │   └── link_lists.bin  [-行]
│   └── chroma.sqlite3  [-行]
├── bin/  (0 py, 0 md)
├── chroma_data/  (0 py, 0 md)
│   └── chroma.sqlite3  [-行]
├── data/  (0 py, 3 md)
│   ├── cache/  (0 py, 0 md)
│   │   ├── bm25_demo_enterprise_kb.pkl  [-行]
│   │   ├── bm25_e2e_rerun.pkl  [-行]
│   │   ├── bm25_proj_psychology.pkl  [-行]
│   │   ├── bm25_test_cache.pkl  [-行]
│   │   ├── docs_default.pkl  [-行]
│   │   ├── docs_demo_enterprise_kb.pkl  [-行]
│   │   ├── docs_e2e_rerun.pkl  [-行]
│   │   ├── docs_proj_psychology.pkl  [-行]
│   │   └── docs_test_doc_cache.pkl  [-行]
│   ├── evaluation/  (0 py, 0 md)
│   │   ├── evaluation_dataset_150_v3_real.json  [1967行]
│   │   ├── evaluation_dataset_150_v4_optimized.json  [1967行]
│   │   ├── evaluation_dataset_150_v5_corrected.json  [1967行]
│   │   ├── evaluation_dataset_20_pilot.json  [262行]
│   │   ├── intent_eval_results.json  [344行]
│   │   ├── intent_eval_results_final.json  [12行]
│   │   ├── intent_eval_results_v2_hybrid.json  [205行]
│   │   ├── intent_eval_results_v2_llm.json  [337行]
│   │   ├── intent_system.json  [34行]
│   │   └── real_user_questions_analysis.json  [38行]
│   ├── full_computer_rag/  (0 py, 0 md)
│   ├── full_docs_rag/  (0 py, 0 md)
│   ├── knowledge_base/  (0 py, 0 md)
│   ├── local_document_rag/  (0 py, 0 md)
│   │   ├── lancedb/  (0 py, 0 md)
│   │   │   └── vectors.lance/  (0 py, 0 md)
│   │   │       ├── _transactions/  (0 py, 0 md)
│   │   │       │   ├── 0-2ec97769-db22-47d0-9a7a-e0e63172c1e0.txn  [-行]
│   │   │       │   ├── 1-e5510a5c-ccfb-4ef8-a45f-1d4d32828236.txn  [-行]
│   │   │       │   ├── 2-9f5322f7-13cc-45e5-ab47-08d17f06c499.txn  [-行]
│   │   │       │   ├── 3-fb7737ce-fa8c-4229-9e16-bf685c2e48ff.txn  [-行]
│   │   │       │   ├── 4-15d7c8f2-c37f-4e9b-8eb4-26d3956589fc.txn  [-行]
│   │   │       │   └── 5-2b5f258b-9026-4e66-ac03-2a7b14dea091.txn  [-行]
│   │   │       ├── _versions/  (0 py, 0 md)
│   │   │       │   ├── 18446744073709551609.manifest  [-行]
│   │   │       │   ├── 18446744073709551610.manifest  [-行]
│   │   │       │   ├── 18446744073709551611.manifest  [-行]
│   │   │       │   ├── 18446744073709551612.manifest  [-行]
│   │   │       │   ├── 18446744073709551613.manifest  [-行]
│   │   │       │   └── 18446744073709551614.manifest  [-行]
│   │   │       └── data/  (0 py, 0 md)
│   │   │           ├── 0011010110010100100100003ab01946cd8ecd170e9e5a1c72.lance  [-行]
│   │   │           ├── 0110001011000001001010003625f44ad7bca67b978658c68e.lance  [-行]
│   │   │           ├── 01111000000011110001011139ed8f430699c1610d9420b2f9.lance  [-行]
│   │   │           ├── 10010101011101111101111196dec949daa3d211a681b52474.lance  [-行]
│   │   │           ├── 101110101010001111111111cdf2c448ee98d144e1be0c7d36.lance  [-行]
│   │   │           └── 1100100001011111110001007e851642dd94f69e489e699194.lance  [-行]
│   │   └── metadata.json  [71145行]
│   ├── matryoshka_pq_rag/  (0 py, 0 md)
│   ├── sample_docs/  (0 py, 3 md)
│   │   ├── enneagram_theory.md  [42行]
│   │   ├── fear_greed_algorithm.md  [31行]
│   │   └── mbti_theory.md  [34行]
│   ├── test_lancedb/  (0 py, 0 md)
│   │   └── test_table.lance/  (0 py, 0 md)
│   │       ├── _transactions/  (0 py, 0 md)
│   │       │   └── 0-860503f4-5137-4c3c-a02e-837ef20d926d.txn  [-行]
│   │       ├── _versions/  (0 py, 0 md)
│   │       │   └── 18446744073709551614.manifest  [-行]
│   │       └── data/  (0 py, 0 md)
│   │           └── 101111101000110001101010bbaf974bfda96324745dc703d7.lance  [-行]
│   ├── chat_history.json  [7281行]
│   ├── knowledge.db  [-行]
│   ├── knowledge_graph.pkl  [-行]
│   ├── test_exact.db  [-行]
│   └── test_exact_match.db  [-行]
├── docs/  (0 py, 134 md)
│   ├── session-digests/  (0 py, 6 md)
│   │   ├── 2026-07-16_162039_b4d2a8a1.md  [577行]
│   │   ├── 2026-07-16_184820_b4d2a8a1.md  [707行]
│   │   ├── 2026-07-18_162511_a1a9f9c6.md  [473行]
│   │   ├── 2026-07-18_170744_a1a9f9c6.md  [632行]
│   │   ├── 2026-07-22_184405_b9111ff6.md  [337行]
│   │   └── 2026-07-22_190421_b9111ff6.md  [248行]
│   ├── 归档_2026-06_旧报告/  (0 py, 24 md)
│   │   ├── Agent_Function_Calling_完整指南.md  [389行]
│   │   ├── Agent_准确率召回率评估报告_2026-06-05.md  [260行]
│   │   ├── Agent_开发总结_最终版.md  [345行]
│   │   ├── Agent_最终测试报告_2026-06-05.md  [290行]
│   │   ├── Agent_测试报告_2026-06-05.md  [238行]
│   │   ├── Agent_测试报告_2026-06-05.md.pre_clean_20260929  [-行]
│   │   ├── Agent_真实数据库对比报告_2026-06-05.md  [325行]
│   │   ├── Agent系统v2.0升级完成报告_2026-06-05.md  [465行]
│   │   ├── Agent系统能力对比_企业要求_2026-06-05.md  [435行]
│   │   ├── LM_Studio模型测试记录.md  [117行]
│   │   ├── RAG评测核心计划_精简版.md  [294行]
│   │   ├── RAG评测系统_详细评分版_使用说明.md  [300行]
│   │   ├── RAG评测系统v3.0_企业级详细说明.md  [378行]
│   │   ├── RAG评测系统完整执行计划_v2.md  [447行]
│   │   ├── RAG评测系统设计方案.md  [284行]
│   │   ├── README.md  [21行]
│   │   ├── README_优化版.md  [396行]
│   │   ├── 项目企业级功能评分报告_2026-06-05.md  [538行]
│   │   ├── 项目企业级评分报告_2026-06-05.md  [472行]
│   │   ├── 项目企业级评分报告_2026-06-05_真实数据版.md  [466行]
│   │   ├── 项目修复报告_2026-06-05.md  [316行]
│   │   ├── 项目全面优化完成报告_2026-06-05.md  [388行]
│   │   ├── 项目全面提升计划_2026-06-05.md  [414行]
│   │   ├── 项目完善方案_基于企业需求_2026-06-05.md  [353行]
│   │   └── 项目评分报告_HR版_2026-06-05.md  [221行]
│   ├── API.md  [268行]
│   ├── architecture.md  [69行]
│   ├── comment_coverage_2026-11-22.md  [207行]
│   ├── Day1_问题记录与解决方案.md  [264行]
│   ├── deep-rag完善工作总结_20260526.md  [290行]
│   ├── deep-rag完善工作最终总结_20260527.md  [296行]
│   ├── DeepRAG_全面文档讲解.md  [299行]
│   ├── DeepRAG_面试完整讲解_简历素材.md  [672行]
│   ├── DeepRAG全面完善计划_v2.3.md  [595行]
│   ├── DeepRAG面试完整讲解稿.md  [629行]
│   ├── deployment_frameworks_comparison.md  [97行]
│   ├── design.md  [69行]
│   ├── DEVELOPMENT.md  [261行]
│   ├── e2e_20_Qdrant已启动_2026-07-22.md  [57行]
│   ├── e2e_20_阻塞报告_2026-07-22.md  [50行]
│   ├── ENHANCEMENT_SUMMARY.md  [45行]
│   ├── free_model_benchmark_data.json  [3133行]
│   ├── free_model_benchmark_data_v2.json  [3443行]
│   ├── free_model_benchmark_data_v3.json  [75行]
│   ├── free_model_benchmark_report.md  [355行]
│   ├── free_model_benchmark_report_v2.md  [340行]
│   ├── free_model_benchmark_report_v3.md  [42行]
│   ├── GPU加速方案.md  [383行]
│   ├── index.md  [422行]
│   ├── moe_model_optimization.md  [110行]
│   ├── Multi-Agent优化完成报告_v2.1.md  [383行]
│   ├── Multi-Agent优化总结_v2.1.md  [303行]
│   ├── Multi-Agent优化方案_v2.1.md  [223行]
│   ├── Multi-Agent架构完善方案_v2.3.md  [518行]
│   ├── Ollama连接问题诊断_2026-06-08.md  [214行]
│   ├── pgvector集成说明.md  [275行]
│   ├── Qdrant研究总结.md  [278行]
│   ├── STRUCTURE_MAP.md  [1284行]
│   ├── style_audit_2026-11-22.md  [62行]
│   ├── test_results_100.md  [194行]
│   ├── trace_summary_2026-11-22.md  [17行]
│   ├── v3.0_免费API集成说明.md  [149行]
│   ├── vector_db_comparison.md  [274行]
│   ├── vllm_integration_plan.md  [626行]
│   ├── Web_Fallback模块完善总结.md  [253行]
│   ├── 企业级对标_面试竞争力手册.md  [245行]
│   ├── 企业级特性完善总结.md  [274行]
│   ├── 全部模型测试最终排名_2026-06-07.md  [263行]
│   ├── 分层存储方案.md  [329行]
│   ├── 半自动模式工作清单_2026-05-27.md  [236行]
│   ├── 半自动模式最终成果报告_2026-05-27.md  [390行]
│   ├── 可观测性集成总结_v2.3.md  [157行]
│   ├── 向量数据库完善工作总结.md  [270行]
│   ├── 向量数据库性能对比报告.md  [230行]
│   ├── 向量检索前沿技术补充_2026.md  [762行]
│   ├── 向量检索性能优化完全指南.md  [515行]
│   ├── 向量检索终极优化方案.md  [639行]
│   ├── 向量索引选择指南.md  [384行]
│   ├── 增强检索模块深度分析_2026-06-07.md  [588行]
│   ├── 增强检索模块运作机制可视化.md  [770行]
│   ├── 增强版知识检索模块说明.md  [425行]
│   ├── 审计真相表_P0.md  [81行]
│   ├── 工作日志_2026-05-27_半自动模式.md  [338行]
│   ├── 工作日志_2026-05-27_向量数据库性能对比与优化.md  [302行]
│   ├── 工作日志_2026-07-11_知识库重建与UI修复.md  [113行]
│   ├── 工作日志_2026-07-12_ChromaDB服务器模式迁移.md  [126行]
│   ├── 工作日志_2026-07-18_建库完成与免费模型.md  [53行]
│   ├── 工作日志_2026-07-18_续作建库与拒识.md  [46行]
│   ├── 工作日志_2026-07-25_GitHub部署与展示页.md  [184行]
│   ├── 工作日志_2026-07-27_部署收尾完成.md  [159行]
│   ├── 工作日志_20260920_网站完善与全量测试与注释率.md  [399行]
│   ├── 工作日志_20260923_公开面清理与口径对齐.md  [690行]
│   ├── 工作日志_20260924_测试判据修复.md  [345行]
│   ├── 工作日志_20260930_口径复扫与对抗题集.md  [245行]
│   ├── 工作日志_20261001_重排实测与测试标记.md  [296行]
│   ├── 快速开始指南_v2.2.md  [333行]
│   ├── 性能优化记录.md  [254行]
│   ├── 成本分析.md  [286行]
│   ├── 打包指南_PyInstaller.md  [57行]
│   ├── 技术博客大纲_Agentic_RAG.html  [-行]
│   ├── 技术实现总结_v2.2.md  [472行]
│   ├── 技术改进说明.md  [367行]
│   ├── 故障排查手册.md  [34行]
│   ├── 未提交改动整理_2026-10-29.md  [71行]
│   ├── 本地LLM完整评分对比表_详细版.md  [237行]
│   ├── 本地LLM完整评分表_最终版_2026-06-07.md  [207行]
│   ├── 本地LLM完整评分表_终极完整版.md  [345行]
│   ├── 本地LLM完整评测报告_实测_2026-06-07.md  [252行]
│   ├── 本地LLM实测性能报告_2026-06-08.md  [210行]
│   ├── 本地LLM最终测试报告_完整版.md  [172行]
│   ├── 本地LLM横向对比最终报告_2026-06-07.md  [300行]
│   ├── 本地LLM测试最终诚实总结_2026-06-07.md  [155行]
│   ├── 本地LLM调用情况分析_v2.3.md  [466行]
│   ├── 架构对比图_知识检索模块.md  [98行]
│   ├── 演示脚本_deep-rag_3分钟版.md  [302行]
│   ├── 生产上线检查清单_与简历口径.md  [121行]
│   ├── 真相大白_是LM_Studio不是Ollama.md  [195行]
│   ├── 知识检索模块改进总结_2026-06-07.md  [450行]
│   ├── 视频内容分类总览_20261019.md  [168行]
│   ├── 视频总结_15个Agent实战_20261019.md  [53行]
│   ├── 视频总结_Gemini6小时课程_20261019.md  [141行]
│   ├── 视频总结_Harness_20261019.md  [61行]
│   ├── 视频方法论研究总结_20261019.md  [307行]
│   ├── 视频索引_三门课_20261019.md  [53行]
│   ├── 评测口径总账_20261019.md  [45行]
│   ├── 部署指南_QdrantCloud_Railway.html  [-行]
│   ├── 集成Agentic_RAG_Agent到Pipeline.md  [194行]
│   ├── 集成测试计划_v2.2.md  [310行]
│   ├── 面试讲解与追问准备_2026-10-29.md  [179行]
│   ├── 面试话术_3分钟电梯演讲.html  [-行]
│   ├── 项目完整工作成果总结.md  [622行]
│   ├── 项目指标检测与完善工作总结.md  [288行]
│   ├── 项目指标检测与完善方案.md  [406行]
│   ├── 项目真实性检查报告.md  [291行]
│   └── 验证测试报告.md  [42行]
├── evaluation/  (6 py, 14 md)
│   ├── reports/  (0 py, 11 md)
│   │   ├── e2e_20_20260722.json  [231行]
│   │   ├── e2e_20_20260722.md  [30行]
│   │   ├── e2e_20_20260722_qdrant_up.json  [231行]
│   │   ├── e2e_20_20260722_qdrant_up.md  [30行]
│   │   ├── e2e_20_20261004_rerun.json  [231行]
│   │   ├── e2e_20_20261004_rerun.md  [30行]
│   │   ├── e2e_20_20261004_rerun2.json  [231行]
│   │   ├── e2e_20_20261004_rerun2.md  [30行]
│   │   ├── e2e_20_rerank_off.json  [231行]
│   │   ├── e2e_20_rerank_off.md  [30行]
│   │   ├── e2e_20_rerank_on.json  [231行]
│   │   ├── e2e_20_rerank_on.md  [30行]
│   │   ├── multidim_20260718_B_97pct.json  [1449行]
│   │   ├── multidim_20260718_B_97pct.md  [119行]
│   │   ├── multidim_latest.json  [1489行]
│   │   ├── multidim_latest.json.partial.json  [5462行]
│   │   ├── multidim_latest.md  [714行]
│   │   ├── 逐题回答_预览版.md  [365行]
│   │   ├── 逐题完整回答.md  [645行]
│   │   └── 逐题完整回答_多学科197_进度.md  [3330行]
│   ├── results/  (0 py, 0 md)
│   │   ├── benchmark_results_lmstudio.json  [93行]
│   │   ├── evaluation_results_deepseek-r1-distill-qwen-14b.json  [107行]
│   │   ├── evaluation_results_gemma-3-12b-it.json  [156行]
│   │   ├── evaluation_results_gemma-3-1b-it.json  [156行]
│   │   ├── evaluation_results_google_gemma-4-e2b.json  [120行]
│   │   ├── evaluation_results_nvidia_nemotron-3-nano-4b.json  [72行]
│   │   └── evaluation_results_nvidia_nemotron-3-nano-4b_stable.json  [114行]
│   ├── adversarial_cases.json  [14行]
│   ├── e2e_20.json  [22行]
│   ├── expand_cases_subdisciplines.py  [206行]
│   ├── feedback_log.json  [16行]
│   ├── golden_test_set.json  [1352行]
│   ├── METRIC_AUDIT.md  [58行]
│   ├── multidim_cases.json  [2965行]
│   ├── multidim_cases_psych_heavy_backup.json  [46行]
│   ├── quick_test.py  [93行]
│   ├── README.md  [302行]
│   ├── run_e2e_20.py  [221行]
│   ├── run_evaluation.py  [443行]
│   ├── run_multidim_eval.py  [874行]
│   ├── test_dataset.json  [402行]
│   ├── verify_trace.py  [89行]
│   └── 评测题库_多学科覆盖说明.md  [72行]
├── evaluation_reports/  (0 py, 4 md)
│   ├── ragas_report_20260521_140012.json  [63行]
│   ├── ragas_report_20260521_140012.md  [140行]
│   ├── 审计复现_2026-10-29.md  [163行]
│   ├── 工程测评_2026-10-29.md  [111行]
│   └── 拒答压力测试_2026-10-29.md  [157行]
├── examples/  (1 py, 0 md)
│   └── demo_multi_agent.py  [238行]
├── hooks/  (1 py, 0 md)
│   └── hook-streamlit.py  [11行]
├── k8s/  (0 py, 1 md)
│   ├── deployment.yaml  [114行]
│   ├── hpa.yaml  [41行]
│   ├── ingress-streamlit.yaml  [35行]
│   ├── ingress.yaml  [24行]
│   ├── README.md  [269行]
│   └── streamlit-deployment.yaml  [81行]
├── logs/  (0 py, 0 md)
│   ├── agent_execution.log  [-行]
│   ├── audit.jsonl  [-行]
│   ├── qdrant.log  [-行]
│   ├── qdrant_docker.log  [-行]
│   └── qdrant_try2.log  [-行]
├── monitoring/  (0 py, 1 md)
│   ├── grafana/  (0 py, 0 md)
│   │   ├── dashboards/  (0 py, 0 md)
│   │   └── provisioning/  (0 py, 0 md)
│   │       ├── dashboards/  (0 py, 0 md)
│   │       │   ├── dashboard.yml  [13行]
│   │       │   └── deeprag-overview.json  [631行]
│   │       └── datasources/  (0 py, 0 md)
│   │           └── datasource.yml  [11行]
│   ├── prometheus/  (0 py, 0 md)
│   │   └── prometheus.yml  [22行]
│   ├── docker-compose.yml  [49行]
│   └── README.md  [90行]
├── prompts/  (0 py, 0 md)
│   ├── compare_v1.txt  [3行]
│   ├── fact_check_system_v1.txt  [19行]
│   ├── generation_system_v1.txt  [15行]
│   ├── metadata.json  [47行]
│   ├── query_analyze_v1.txt  [18行]
│   ├── strategy_analytical_v1.txt  [2行]
│   ├── strategy_concise_v1.txt  [2行]
│   ├── strategy_cot_v1.txt  [2行]
│   ├── strategy_direct_v1.txt  [2行]
│   └── strategy_socratic_v1.txt  [2行]
├── qdrant_storage/  (0 py, 0 md)
│   ├── aliases/  (0 py, 0 md)
│   │   └── data.json  [1行]
│   ├── collections/  (0 py, 0 md)
│   │   └── general_kb/  (0 py, 0 md)
│   │       ├── 0/  (0 py, 0 md)
│   │       │   ├── segments/  (0 py, 0 md)
│   │       │   │   ├── 08ee5096-ce9b-4864-a954-c6636c9aa010/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   └── config.json  [1行]
│   │       │   │   │   ├── payload_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── bitmask.dat  [-行]
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── gaps.dat  [-行]
│   │       │   │   │   │   ├── page_0.dat  [-行]
│   │       │   │   │   │   └── tracker.dat  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── chunk_0.mmap  [-行]
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── mutable_id_tracker.mappings  [-行]
│   │       │   │   │   ├── mutable_id_tracker.versions  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 0a0f725d-5058-4350-bc37-6bae80b68e1f/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   └── config.json  [1行]
│   │       │   │   │   ├── payload_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── bitmask.dat  [-行]
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── gaps.dat  [-行]
│   │       │   │   │   │   ├── page_0.dat  [-行]
│   │       │   │   │   │   └── tracker.dat  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── chunk_0.mmap  [-行]
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── mutable_id_tracker.mappings  [-行]
│   │       │   │   │   ├── mutable_id_tracker.versions  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 0efdfa97-bdc4-421b-9fbb-28dca38ccbc2/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   └── config.json  [1行]
│   │       │   │   │   ├── payload_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── bitmask.dat  [-行]
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── gaps.dat  [-行]
│   │       │   │   │   │   ├── page_0.dat  [-行]
│   │       │   │   │   │   └── tracker.dat  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── chunk_0.mmap  [-行]
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── mutable_id_tracker.mappings  [-行]
│   │       │   │   │   ├── mutable_id_tracker.versions  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 1c4e3c3c-23ea-4d0e-bbab-d4927f49a13a/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   └── config.json  [1行]
│   │       │   │   │   ├── payload_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── bitmask.dat  [-行]
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── gaps.dat  [-行]
│   │       │   │   │   │   ├── page_0.dat  [-行]
│   │       │   │   │   │   └── tracker.dat  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── chunk_0.mmap  [-行]
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── mutable_id_tracker.mappings  [-行]
│   │       │   │   │   ├── mutable_id_tracker.versions  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 29ad2d5d-44b3-475f-a5b1-92f3f85ca468/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   └── config.json  [1行]
│   │       │   │   │   ├── payload_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── bitmask.dat  [-行]
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── gaps.dat  [-行]
│   │       │   │   │   │   ├── page_0.dat  [-行]
│   │       │   │   │   │   └── tracker.dat  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── chunk_0.mmap  [-行]
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── mutable_id_tracker.mappings  [-行]
│   │       │   │   │   ├── mutable_id_tracker.versions  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 5597e167-7a48-4d5e-a65a-f1de2df41bf6/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   └── config.json  [1行]
│   │       │   │   │   ├── payload_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── bitmask.dat  [-行]
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── gaps.dat  [-行]
│   │       │   │   │   │   ├── page_0.dat  [-行]
│   │       │   │   │   │   └── tracker.dat  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── chunk_0.mmap  [-行]
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── mutable_id_tracker.mappings  [-行]
│   │       │   │   │   ├── mutable_id_tracker.versions  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 9f49f006-190d-43c0-a1e9-1c9c48f8101f/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   └── config.json  [1行]
│   │       │   │   │   ├── payload_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── bitmask.dat  [-行]
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── gaps.dat  [-行]
│   │       │   │   │   │   ├── page_0.dat  [-行]
│   │       │   │   │   │   └── tracker.dat  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── chunk_0.mmap  [-行]
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── mutable_id_tracker.mappings  [-行]
│   │       │   │   │   ├── mutable_id_tracker.versions  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   └── b66ef757-80ba-47df-970a-4ddf7dd590ec/  (0 py, 0 md)
│   │       │   │       ├── payload_index/  (0 py, 0 md)
│   │       │   │       │   └── config.json  [1行]
│   │       │   │       ├── payload_storage/  (0 py, 0 md)
│   │       │   │       │   ├── bitmask.dat  [-行]
│   │       │   │       │   ├── config.json  [1行]
│   │       │   │       │   ├── gaps.dat  [-行]
│   │       │   │       │   ├── page_0.dat  [-行]
│   │       │   │       │   └── tracker.dat  [-行]
│   │       │   │       ├── vector_storage/  (0 py, 0 md)
│   │       │   │       │   ├── deleted/  (0 py, 0 md)
│   │       │   │       │   │   ├── flags_a.dat  [-行]
│   │       │   │       │   │   └── status.dat  [-行]
│   │       │   │       │   └── vectors/  (0 py, 0 md)
│   │       │   │       │       ├── chunk_0.mmap  [-行]
│   │       │   │       │       ├── config.json  [1行]
│   │       │   │       │       └── status.dat  [-行]
│   │       │   │       ├── mutable_id_tracker.mappings  [-行]
│   │       │   │       ├── mutable_id_tracker.versions  [-行]
│   │       │   │       ├── segment.json  [1行]
│   │       │   │       └── version.info  [-行]
│   │       │   ├── wal/  (0 py, 0 md)
│   │       │   │   ├── first-index  [-行]
│   │       │   │   ├── open-1  [-行]
│   │       │   │   └── open-2  [-行]
│   │       │   ├── newest_clocks.json  [1行]
│   │       │   ├── replica_state.json  [1行]
│   │       │   └── shard_config.json  [1行]
│   │       ├── config.json  [1行]
│   │       ├── shard_key_mapping.json  [1行]
│   │       ├── shard_key_mapping.json.bak_before_fix_20261004  [-行]
│   │       └── version.info  [-行]
│   ├── meta.json  [1行]
│   └── raft_state.json  [1行]
├── scripts/  (72 py, 1 md)
│   ├── benchmark/  (1 py, 0 md)
│   │   └── benchmark_llm.py  [89行]
│   ├── benchmarks/  (4 py, 0 md)
│   │   ├── benchmark_additional_dbs.py  [338行]
│   │   ├── benchmark_pgvector_qdrant.py  [208行]
│   │   ├── benchmark_rag.py  [166行]
│   │   └── benchmark_vector_db_write.py  [289行]
│   ├── demo/  (1 py, 0 md)
│   │   └── demo_agentic_agent.py  [337行]
│   ├── demos/  (6 py, 0 md)
│   │   ├── debug_search.py  [37行]
│   │   ├── demo_adaptive_retriever.py  [207行]
│   │   ├── demo_app_final.py  [526行]
│   │   ├── rag_demo.py  [130行]
│   │   ├── simple_rag_demo.py  [171行]
│   │   └── simple_rag_test.py  [71行]
│   ├── evaluate/  (4 py, 0 md)
│   │   ├── evaluate_all_final.py  [170行]
│   │   ├── evaluate_llm_quality.py  [310行]
│   │   ├── evaluate_stable.py  [136行]
│   │   └── evaluate_ultra_stable.py  [178行]
│   ├── evaluation/  (4 py, 1 md)
│   │   ├── build_qrels.py  [367行]
│   │   ├── rag_evaluation_v3.py  [587行]
│   │   ├── README.md  [86行]
│   │   ├── run_retrieval_eval.py  [343行]
│   │   └── verify_e2e.py  [497行]
│   ├── experiments/  (14 py, 0 md)
│   │   ├── adaptive_retriever.py  [428行]
│   │   ├── benchmark_index_comparison.py  [347行]
│   │   ├── benchmark_vector_dbs.py  [399行]
│   │   ├── binary_quantization.py  [455行]
│   │   ├── chunked_metadata.py  [255行]
│   │   ├── local_document_rag.py  [376行]
│   │   ├── matryoshka_pq_rag.py  [355行]
│   │   ├── matryoshka_rq_rag.py  [375行]
│   │   ├── pgvector_retriever.py  [215行]
│   │   ├── pq_compressor.py  [192行]
│   │   ├── qdrant_retriever.py  [283行]
│   │   ├── rq_compressor.py  [288行]
│   │   ├── scalar_quantization.py  [389行]
│   │   └── tiered_storage.py  [245行]
│   ├── indexing/  (4 py, 0 md)
│   │   ├── index_all_docs.py  [59行]
│   │   ├── indexer_extended_lancedb.py  [491行]
│   │   ├── smart_full_indexer_v6_multiprocess.py  [350行]
│   │   └── 全盘索引器_v1.py  [449行]
│   ├── migration/  (5 py, 0 md)
│   │   ├── cleanup_chromadb.py  [70行]
│   │   ├── create_faiss_from_chroma.py  [223行]
│   │   ├── create_faiss_hotcache.py  [207行]
│   │   ├── migrate_all_to_lancedb.py  [233行]
│   │   └── migrate_chroma_to_lance.py  [149行]
│   ├── __init__.py  [1行]
│   ├── api.py  [1267行]
│   ├── benchmark_free_models.py  [824行]
│   ├── benchmark_free_models_v2.py  [877行]
│   ├── benchmark_free_models_v3.py  [706行]
│   ├── benchmark_test.py  [551行]
│   ├── build_all_projects_kb.py  [422行]
│   ├── build_all_projects_qdrant.py  [860行]
│   ├── build_review_packages.py  [129行]
│   ├── build_structure_map.py  [77行]
│   ├── build_test_set.py  [210行]
│   ├── check_eval_gate.py  [73行]
│   ├── comment_ratio_check.py  [72行]
│   ├── comprehensive_test.py  [589行]
│   ├── finalize_free_model_report.py  [310行]
│   ├── generate_ragas_report.py  [250行]
│   ├── index_knowledge_base.py  [319行]
│   ├── lora_finetune.py  [417行]
│   ├── mcp_server.py  [341行]
│   ├── measure_comment_coverage.py  [97行]
│   ├── probe_demo_link.py  [379行]
│   ├── quick_verify.py  [161行]
│   ├── rerank_ab_test.py  [185行]
│   ├── run_all_tests.py  [92行]
│   ├── run_free_model_compare.py  [388行]
│   ├── run_free_model_compare_rest.py  [353行]
│   ├── run_pyramid_tests.py  [439行]
│   ├── seed_qdrant_cloud.py  [261行]
│   ├── verify_project_kbs.py  [85行]
│   └── verify_streamlit_ui.py  [417行]
├── showcase/  (0 py, 1 md)
│   ├── assets/  (0 py, 0 md)
│   │   ├── css/  (0 py, 0 md)
│   │   │   └── style.css  [-行]
│   │   ├── data/  (0 py, 0 md)
│   │   │   ├── metrics.json  [73行]
│   │   │   └── vector-db.json  [52行]
│   │   ├── js/  (0 py, 0 md)
│   │   │   ├── charts.js  [-行]
│   │   │   ├── main.js  [-行]
│   │   │   ├── pipeline.js  [-行]
│   │   │   └── routing.js  [-行]
│   │   └── logo.svg  [-行]
│   ├── 404.html  [-行]
│   ├── index.html  [-行]
│   └── README.md  [52行]
├── snapshots/  (0 py, 0 md)
│   ├── general_kb/  (0 py, 0 md)
│   ├── proj_api_router/  (0 py, 0 md)
│   ├── proj_assistant/  (0 py, 0 md)
│   ├── proj_ideas/  (0 py, 0 md)
│   ├── proj_psychology/  (0 py, 0 md)
│   ├── proj_thesis/  (0 py, 0 md)
│   ├── proj_work/  (0 py, 0 md)
│   ├── proj_zhesi/  (0 py, 0 md)
│   └── tmp/  (0 py, 0 md)
│       └── upload/  (0 py, 0 md)
├── src/  (118 py, 1 md)
│   ├── agents/  (19 py, 0 md)
│   │   ├── coordination/  (4 py, 0 md)
│   │   │   ├── __init__.py  [18行]
│   │   │   ├── message_bus.py  [163行]
│   │   │   ├── retry_handler.py  [235行]
│   │   │   └── smart_router.py  [166行]
│   │   ├── __init__.py  [26行]
│   │   ├── a2a_protocol.py  [654行]
│   │   ├── agentic_rag_agent.py  [410行]
│   │   ├── citation_extractor.py  [321行]
│   │   ├── citation_validator.py  [139行]
│   │   ├── code_agent.py  [574行]
│   │   ├── conflict_resolver.py  [152行]
│   │   ├── dialog_context.py  [121行]
│   │   ├── doc_grader.py  [233行]
│   │   ├── dual_agent.py  [683行]
│   │   ├── error_book.py  [297行]
│   │   ├── fact_checker.py  [237行]
│   │   ├── generator.py  [654行]
│   │   ├── glm_tools.py  [338行]
│   │   └── query_analyzer.py  [359行]
│   ├── api/  (2 py, 0 md)
│   │   ├── __init__.py  [1行]
│   │   └── sse_stream.py  [198行]
│   ├── deep_rag.egg-info/  (0 py, 0 md)
│   ├── evaluation/  (6 py, 0 md)
│   │   ├── __init__.py  [0行]
│   │   ├── intent_evaluator.py  [207行]
│   │   ├── llm_judge.py  [366行]
│   │   ├── metrics.py  [84行]
│   │   ├── multi_agent_metrics.py  [428行]
│   │   └── ragas_evaluator.py  [376行]
│   ├── intent/  (2 py, 0 md)
│   │   ├── __init__.py  [1行]
│   │   └── intent_classifier_v2.py  [394行]
│   ├── llm/  (11 py, 0 md)
│   │   ├── __init__.py  [20行]
│   │   ├── constrained_decoder.py  [293行]
│   │   ├── failover.py  [231行]
│   │   ├── gateway.py  [287行]
│   │   ├── model_router.py  [281行]
│   │   ├── model_router_wrapper.py  [276行]
│   │   ├── ollama_helper.py  [134行]
│   │   ├── prompt_cache.py  [317行]
│   │   ├── prompt_compressor.py  [220行]
│   │   ├── prompt_templates.py  [471行]
│   │   ├── rate_limiter.py  [179行]
│   │   └── semantic_cache.py  [254行]
│   ├── multitenant/  (2 py, 0 md)
│   │   ├── __init__.py  [62行]
│   │   └── context.py  [348行]
│   ├── observability/  (4 py, 0 md)
│   │   ├── __init__.py  [66行]
│   │   ├── cost_tracker.py  [652行]
│   │   ├── pii.py  [529行]
│   │   └── tracer.py  [453行]
│   ├── pipeline/  (5 py, 0 md)
│   │   ├── __init__.py  [4行]
│   │   ├── build.py  [836行]
│   │   ├── caches.py  [297行]
│   │   ├── query_runner.py  [147行]
│   │   └── run.py  [959行]
│   ├── prompts/  (0 py, 0 md)
│   ├── rag/  (4 py, 0 md)
│   │   ├── __init__.py  [4行]
│   │   ├── function_calling.py  [248行]
│   │   ├── guards.py  [354行]
│   │   └── react.py  [493行]
│   ├── reliability/  (2 py, 1 md)
│   │   ├── __init__.py  [5行]
│   │   ├── degrade.py  [79行]
│   │   └── README.md  [23行]
│   ├── retrieval/  (32 py, 0 md)
│   │   ├── parsers/  (7 py, 0 md)
│   │   │   ├── __init__.py  [132行]
│   │   │   ├── docx.py  [138行]
│   │   │   ├── markdown.py  [102行]
│   │   │   ├── pdf.py  [63行]
│   │   │   ├── plain.py  [82行]
│   │   │   ├── pptx.py  [77行]
│   │   │   └── xlsx.py  [80行]
│   │   ├── __init__.py  [0行]
│   │   ├── agent_router.py  [211行]
│   │   ├── agentic_tools.py  [457行]
│   │   ├── bm25_retriever.py  [244行]
│   │   ├── cache.py  [474行]
│   │   ├── chunk_schema.py  [139行]
│   │   ├── collection_router.py  [210行]
│   │   ├── enhanced_knowledge_retrieval.py  [630行]
│   │   ├── fusion.py  [99行]
│   │   ├── hallucination_aware_retriever.py  [247行]
│   │   ├── hybrid.py  [133行]
│   │   ├── hybrid_retriever.py  [246行]
│   │   ├── incremental.py  [234行]
│   │   ├── indexer.py  [491行]
│   │   ├── project_collections.py  [76行]
│   │   ├── qdrant_client_factory.py  [78行]
│   │   ├── qdrant_hybrid.py  [266行]
│   │   ├── qdrant_indexer.py  [758行]
│   │   ├── qdrant_retriever.py  [170行]
│   │   ├── query_optimizer.py  [152行]
│   │   ├── reranker.py  [240行]
│   │   ├── source_filter.py  [85行]
│   │   ├── unified_retriever.py  [161行]
│   │   ├── vector_db_manager.py  [511行]
│   │   └── web_fallback.py  [968行]
│   ├── security/  (5 py, 0 md)
│   │   ├── __init__.py  [38行]
│   │   ├── api_auth.py  [151行]
│   │   ├── audit.py  [71行]
│   │   ├── input_guard.py  [115行]
│   │   └── rate_limiter.py  [63行]
│   ├── tools/  (12 py, 0 md)
│   │   ├── modules/  (6 py, 0 md)
│   │   │   ├── __init__.py  [24行]
│   │   │   ├── conversation_memory.py  [300行]
│   │   │   ├── prompt_manager.py  [436行]
│   │   │   ├── retry_manager.py  [335行]
│   │   │   ├── structured_logger.py  [357行]
│   │   │   └── task_planner.py  [256行]
│   │   ├── __init__.py  [29行]
│   │   ├── agent_executor_v2.py  [579行]
│   │   ├── builtin_tools.py  [276行]
│   │   ├── mcp_server.py  [926行]
│   │   ├── skill_system.py  [467行]
│   │   └── tool_registry.py  [197行]
│   ├── ui/  (6 py, 0 md)
│   │   ├── __init__.py  [0行]
│   │   ├── config_persistence.py  [61行]
│   │   ├── evaluation_engine.py  [230行]
│   │   ├── history_manager.py  [114行]
│   │   ├── model_cache.py  [39行]
│   │   └── vector_db_manager.py  [364行]
│   ├── __init__.py  [0行]
│   ├── config.py  [668行]
│   ├── graph.py  [180行]
│   ├── logging_config.py  [78行]
│   ├── pipeline_routing.py  [114行]
│   └── state.py  [107行]
├── storage/  (0 py, 0 md)
│   ├── aliases/  (0 py, 0 md)
│   │   └── data.json  [1行]
│   ├── collections/  (0 py, 0 md)
│   │   ├── proj_psychology/  (0 py, 0 md)
│   │   │   ├── 0/  (0 py, 0 md)
│   │   │   │   ├── segments/  (0 py, 0 md)
│   │   │   │   │   ├── 066047af-b2ad-4be7-873c-34cd37570ad3/  (0 py, 0 md)
│   │   │   │   │   │   ├── payload_index/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── config.json  [1行]
│   │   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   │   └── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │   │   │   │   ├── flags_a.dat  [-行]
│   │   │   │   │   │   │   │   └── status.dat  [-行]
│   │   │   │   │   │   │   └── vectors/  (0 py, 0 md)
│   │   │   │   │   │   │       ├── config.json  [1行]
│   │   │   │   │   │   │       └── status.dat  [-行]
│   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   ├── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── segment.json  [1行]
│   │   │   │   │   │   └── version.info  [-行]
│   │   │   │   │   ├── 4781e1dc-080b-4942-a691-d3ee2ae744aa/  (0 py, 0 md)
│   │   │   │   │   │   ├── payload_index/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── config.json  [1行]
│   │   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   │   └── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │   │   │   │   ├── flags_a.dat  [-行]
│   │   │   │   │   │   │   │   └── status.dat  [-行]
│   │   │   │   │   │   │   └── vectors/  (0 py, 0 md)
│   │   │   │   │   │   │       ├── config.json  [1行]
│   │   │   │   │   │   │       └── status.dat  [-行]
│   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   ├── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── segment.json  [1行]
│   │   │   │   │   │   └── version.info  [-行]
│   │   │   │   │   ├── 4a41c20e-733a-415c-8313-c13e46399e73/  (0 py, 0 md)
│   │   │   │   │   │   ├── payload_index/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── config.json  [1行]
│   │   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   │   └── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │   │   │   │   ├── flags_a.dat  [-行]
│   │   │   │   │   │   │   │   └── status.dat  [-行]
│   │   │   │   │   │   │   └── vectors/  (0 py, 0 md)
│   │   │   │   │   │   │       ├── config.json  [1行]
│   │   │   │   │   │   │       └── status.dat  [-行]
│   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   ├── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── segment.json  [1行]
│   │   │   │   │   │   └── version.info  [-行]
│   │   │   │   │   ├── 55671016-d944-4af4-85de-7f66e04b893b/  (0 py, 0 md)
│   │   │   │   │   │   ├── payload_index/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── config.json  [1行]
│   │   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   │   └── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │   │   │   │   ├── flags_a.dat  [-行]
│   │   │   │   │   │   │   │   └── status.dat  [-行]
│   │   │   │   │   │   │   └── vectors/  (0 py, 0 md)
│   │   │   │   │   │   │       ├── config.json  [1行]
│   │   │   │   │   │   │       └── status.dat  [-行]
│   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   ├── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── segment.json  [1行]
│   │   │   │   │   │   └── version.info  [-行]
│   │   │   │   │   ├── 5a0d0b64-da5f-484d-94c8-ac762b3c313d/  (0 py, 0 md)
│   │   │   │   │   │   ├── payload_index/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── config.json  [1行]
│   │   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   │   └── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │   │   │   │   ├── flags_a.dat  [-行]
│   │   │   │   │   │   │   │   └── status.dat  [-行]
│   │   │   │   │   │   │   └── vectors/  (0 py, 0 md)
│   │   │   │   │   │   │       ├── config.json  [1行]
│   │   │   │   │   │   │       └── status.dat  [-行]
│   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   ├── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── segment.json  [1行]
│   │   │   │   │   │   └── version.info  [-行]
│   │   │   │   │   ├── 5e817c7f-db2b-4f0f-a05e-696eb9272f48/  (0 py, 0 md)
│   │   │   │   │   │   ├── payload_index/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── config.json  [1行]
│   │   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   │   └── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │   │   │   │   ├── flags_a.dat  [-行]
│   │   │   │   │   │   │   │   └── status.dat  [-行]
│   │   │   │   │   │   │   └── vectors/  (0 py, 0 md)
│   │   │   │   │   │   │       ├── config.json  [1行]
│   │   │   │   │   │   │       └── status.dat  [-行]
│   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   ├── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── segment.json  [1行]
│   │   │   │   │   │   └── version.info  [-行]
│   │   │   │   │   ├── a89d73db-16e8-474d-9664-ea2779c214c3/  (0 py, 0 md)
│   │   │   │   │   │   ├── payload_index/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── config.json  [1行]
│   │   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   │   └── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │   │   │   │   ├── flags_a.dat  [-行]
│   │   │   │   │   │   │   │   └── status.dat  [-行]
│   │   │   │   │   │   │   └── vectors/  (0 py, 0 md)
│   │   │   │   │   │   │       ├── config.json  [1行]
│   │   │   │   │   │   │       └── status.dat  [-行]
│   │   │   │   │   │   ├── CURRENT  [-行]
│   │   │   │   │   │   ├── IDENTITY  [-行]
│   │   │   │   │   │   ├── LOCK  [-行]
│   │   │   │   │   │   ├── LOG  [-行]
│   │   │   │   │   │   ├── MANIFEST-000005  [-行]
│   │   │   │   │   │   ├── OPTIONS-000007  [-行]
│   │   │   │   │   │   ├── segment.json  [1行]
│   │   │   │   │   │   └── version.info  [-行]
│   │   │   │   │   └── aed70600-29f7-4842-aafa-3a0626fce118/  (0 py, 0 md)
│   │   │   │   │       ├── payload_index/  (0 py, 0 md)
│   │   │   │   │       │   ├── config.json  [1行]
│   │   │   │   │       │   ├── CURRENT  [-行]
│   │   │   │   │       │   ├── IDENTITY  [-行]
│   │   │   │   │       │   ├── LOCK  [-行]
│   │   │   │   │       │   ├── LOG  [-行]
│   │   │   │   │       │   ├── MANIFEST-000005  [-行]
│   │   │   │   │       │   └── OPTIONS-000007  [-行]
│   │   │   │   │       ├── vector_storage/  (0 py, 0 md)
│   │   │   │   │       │   ├── deleted/  (0 py, 0 md)
│   │   │   │   │       │   │   ├── flags_a.dat  [-行]
│   │   │   │   │       │   │   └── status.dat  [-行]
│   │   │   │   │       │   └── vectors/  (0 py, 0 md)
│   │   │   │   │       │       ├── config.json  [1行]
│   │   │   │   │       │       └── status.dat  [-行]
│   │   │   │   │       ├── CURRENT  [-行]
│   │   │   │   │       ├── IDENTITY  [-行]
│   │   │   │   │       ├── LOCK  [-行]
│   │   │   │   │       ├── LOG  [-行]
│   │   │   │   │       ├── MANIFEST-000005  [-行]
│   │   │   │   │       ├── OPTIONS-000007  [-行]
│   │   │   │   │       ├── segment.json  [1行]
│   │   │   │   │       └── version.info  [-行]
│   │   │   │   ├── wal/  (0 py, 0 md)
│   │   │   │   │   ├── first-index  [-行]
│   │   │   │   │   ├── open-1  [-行]
│   │   │   │   │   └── open-2  [-行]
│   │   │   │   ├── replica_state.json  [1行]
│   │   │   │   └── shard_config.json  [1行]
│   │   │   ├── config.json  [1行]
│   │   │   └── version.info  [-行]
│   │   └── proj_work/  (0 py, 0 md)
│   │       ├── 0/  (0 py, 0 md)
│   │       │   ├── segments/  (0 py, 0 md)
│   │       │   │   ├── 0f3e6535-510d-4db1-8dda-3cd2ed17f125/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   │   ├── LOCK  [-行]
│   │       │   │   │   │   ├── LOG  [-行]
│   │       │   │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   │   └── OPTIONS-000007  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   ├── LOCK  [-行]
│   │       │   │   │   ├── LOG  [-行]
│   │       │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   ├── OPTIONS-000007  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 0f746f38-c0f0-43b9-8ea7-6a032d53f80c/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   │   ├── LOCK  [-行]
│   │       │   │   │   │   ├── LOG  [-行]
│   │       │   │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   │   └── OPTIONS-000007  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   ├── LOCK  [-行]
│   │       │   │   │   ├── LOG  [-行]
│   │       │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   ├── OPTIONS-000007  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 165c1496-b04c-4db4-b03c-0cd81b20c574/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   │   ├── LOCK  [-行]
│   │       │   │   │   │   ├── LOG  [-行]
│   │       │   │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   │   └── OPTIONS-000007  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   ├── LOCK  [-行]
│   │       │   │   │   ├── LOG  [-行]
│   │       │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   ├── OPTIONS-000007  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 44ae34b5-6fb5-4499-8ed3-4f9c3cd892ee/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   │   ├── LOCK  [-行]
│   │       │   │   │   │   ├── LOG  [-行]
│   │       │   │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   │   └── OPTIONS-000007  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   ├── LOCK  [-行]
│   │       │   │   │   ├── LOG  [-行]
│   │       │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   ├── OPTIONS-000007  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 5bb3fe51-6773-46cb-97a8-28a59f83f71e/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   │   ├── LOCK  [-行]
│   │       │   │   │   │   ├── LOG  [-行]
│   │       │   │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   │   └── OPTIONS-000007  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   ├── LOCK  [-行]
│   │       │   │   │   ├── LOG  [-行]
│   │       │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   ├── OPTIONS-000007  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── 69b8ce2f-e1c6-4f37-84f8-ee616a107a22/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   │   ├── LOCK  [-行]
│   │       │   │   │   │   ├── LOG  [-行]
│   │       │   │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   │   └── OPTIONS-000007  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   ├── LOCK  [-行]
│   │       │   │   │   ├── LOG  [-行]
│   │       │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   ├── OPTIONS-000007  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   ├── bd25899a-5613-484d-a3e6-4587586485a6/  (0 py, 0 md)
│   │       │   │   │   ├── payload_index/  (0 py, 0 md)
│   │       │   │   │   │   ├── config.json  [1行]
│   │       │   │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   │   ├── LOCK  [-行]
│   │       │   │   │   │   ├── LOG  [-行]
│   │       │   │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   │   └── OPTIONS-000007  [-行]
│   │       │   │   │   ├── vector_storage/  (0 py, 0 md)
│   │       │   │   │   │   ├── deleted/  (0 py, 0 md)
│   │       │   │   │   │   │   ├── flags_a.dat  [-行]
│   │       │   │   │   │   │   └── status.dat  [-行]
│   │       │   │   │   │   └── vectors/  (0 py, 0 md)
│   │       │   │   │   │       ├── config.json  [1行]
│   │       │   │   │   │       └── status.dat  [-行]
│   │       │   │   │   ├── CURRENT  [-行]
│   │       │   │   │   ├── IDENTITY  [-行]
│   │       │   │   │   ├── LOCK  [-行]
│   │       │   │   │   ├── LOG  [-行]
│   │       │   │   │   ├── MANIFEST-000005  [-行]
│   │       │   │   │   ├── OPTIONS-000007  [-行]
│   │       │   │   │   ├── segment.json  [1行]
│   │       │   │   │   └── version.info  [-行]
│   │       │   │   └── dc082537-a0fb-4725-963d-fad8dd086296/  (0 py, 0 md)
│   │       │   │       ├── payload_index/  (0 py, 0 md)
│   │       │   │       │   ├── config.json  [1行]
│   │       │   │       │   ├── CURRENT  [-行]
│   │       │   │       │   ├── IDENTITY  [-行]
│   │       │   │       │   ├── LOCK  [-行]
│   │       │   │       │   ├── LOG  [-行]
│   │       │   │       │   ├── MANIFEST-000005  [-行]
│   │       │   │       │   └── OPTIONS-000007  [-行]
│   │       │   │       ├── vector_storage/  (0 py, 0 md)
│   │       │   │       │   ├── deleted/  (0 py, 0 md)
│   │       │   │       │   │   ├── flags_a.dat  [-行]
│   │       │   │       │   │   └── status.dat  [-行]
│   │       │   │       │   └── vectors/  (0 py, 0 md)
│   │       │   │       │       ├── config.json  [1行]
│   │       │   │       │       └── status.dat  [-行]
│   │       │   │       ├── CURRENT  [-行]
│   │       │   │       ├── IDENTITY  [-行]
│   │       │   │       ├── LOCK  [-行]
│   │       │   │       ├── LOG  [-行]
│   │       │   │       ├── MANIFEST-000005  [-行]
│   │       │   │       ├── OPTIONS-000007  [-行]
│   │       │   │       ├── segment.json  [1行]
│   │       │   │       └── version.info  [-行]
│   │       │   ├── wal/  (0 py, 0 md)
│   │       │   │   ├── first-index  [-行]
│   │       │   │   ├── open-1  [-行]
│   │       │   │   └── open-2  [-行]
│   │       │   ├── replica_state.json  [1行]
│   │       │   └── shard_config.json  [1行]
│   │       ├── config.json  [1行]
│   │       └── version.info  [-行]
│   └── raft_state.json  [1行]
├── tests/  (51 py, 0 md)
│   ├── reports/  (0 py, 0 md)
│   │   └── pyramid_report_20260801_110546.json  [21行]
│   ├── unit/  (2 py, 0 md)
│   │   ├── __init__.py  [0行]
│   │   └── test_config_enhanced.py  [70行]
│   ├── __init__.py  [0行]
│   ├── agent_precision_recall_benchmark.py  [317行]
│   ├── agent_vs_real_db_benchmark.py  [202行]
│   ├── conftest.py  [93行]
│   ├── faiss_memory_benchmark.py  [135行]
│   ├── test_accuracy.py  [149行]
│   ├── test_agent_complete.py  [134行]
│   ├── test_agent_router.py  [294行]
│   ├── test_agentic_integration.py  [85行]
│   ├── test_agentic_rag_agent.py  [273行]
│   ├── test_agentic_tools.py  [327行]
│   ├── test_api.py  [94行]
│   ├── test_app_features.py  [366行]
│   ├── test_cerebras_real_smoke.py  [75行]
│   ├── test_chunker.py  [217行]
│   ├── test_code_agent.py  [322行]
│   ├── test_config.py  [122行]
│   ├── test_dialog_context.py  [62行]
│   ├── test_e2e.py  [257行]
│   ├── test_e2e_benchmark.py  [127行]
│   ├── test_e2e_comprehensive.py  [133行]
│   ├── test_enhanced_knowledge_retrieval.py  [257行]
│   ├── test_full_agent.py  [430行]
│   ├── test_graph_nodes.py  [150行]
│   ├── test_integration_v2_2.py  [131行]
│   ├── test_intent_comparison.py  [304行]
│   ├── test_lm_studio_models.py  [156行]
│   ├── test_mcp_server.py  [114行]
│   ├── test_model_router_integration.py  [105行]
│   ├── test_multi_agent_optimization.py  [501行]
│   ├── test_multitenant_context.py  [383行]
│   ├── test_observability_cost_and_metrics.py  [320行]
│   ├── test_observability_pii.py  [382行]
│   ├── test_qdrant_e2e_real.py  [129行]
│   ├── test_qdrant_retriever.py  [199行]
│   ├── test_qdrant_server_integration.py  [165行]
│   ├── test_qdrant_stability.py  [429行]
│   ├── test_quick_validation.py  [306行]
│   ├── test_ragas.py  [246行]
│   ├── test_realtime_query.py  [54行]
│   ├── test_refuse_guard.py  [57行]
│   ├── test_reliability_degrade.py  [26行]
│   ├── test_reranker.py  [129行]
│   ├── test_security.py  [69行]
│   ├── test_self_rag_route.py  [66行]
│   ├── test_streamlit_ui.py  [91行]
│   ├── test_v2_4_react.py  [526行]
│   ├── test_web_fallback.py  [167行]
│   └── test_web_fallback_free.py  [60行]
├── _verify.py  [88行]
├── api.py  [16行]
├── app.py  [2512行]
├── CHANGELOG.md  [87行]
├── CLAUDE.md  [567行]
├── codecov.yml  [30行]
├── CONTRIBUTING.md  [333行]
├── deep-rag.spec  [-行]
├── docker-compose.yml  [130行]
├── Dockerfile  [-行]
├── Dockerfile.streamlit  [-行]
├── faiss_hotcache.index  [-行]
├── faiss_hotcache.pkl  [-行]
├── index.html  [-行]
├── index.md  [278行]
├── LICENSE  [-行]
├── menu.bat  [-行]
├── pyproject.toml  [116行]
├── rag_evaluation_template.xlsx  [-行]
├── railway.json  [14行]
├── README.md  [736行]
├── requirements.lock.txt  [169行]
├── requirements.txt  [53行]
├── run_app.py  [42行]
├── run_full_rag.sh  [-行]
├── SECURITY.md  [143行]
├── start_mcp_server.py  [64行]
├── test_database.db  [-行]
├── test_rag_battery.py  [181行]
├── test_rag_stdout.txt  [0行]
├── test_retrieval_only.py  [239行]
└── test_retrieval_results.json  [344行]
```


## 关键文件索引

| 文件 | 用途 |
|---|---|
| README.md ✅ | 项目门面：指标口径、指标审计表、Known Limitations |
| src/graph.py ✅ | LangGraph 状态机 / 9 节点管线定义 |
| src/pipeline/build.py ✅ | 管线构建与节点装配 |
| src/retrieval/hybrid.py ✅ | 混合检索（向量+BM25+RRF） |
| src/retrieval/fusion.py ✅ | RRF 融合权威实现 |
| src/retrieval/reranker.py ✅ | Cross-Encoder 精排 |
| src/evaluation/ragas_evaluator.py ✅ | 离线四指标启发式实现 |
| src/evaluation/metrics.py ✅ | 检索/生成指标 |
| src/evaluation/llm_judge.py ✅ | LLM judge |
| src/observability/tracer.py ✅ | Langfuse 追踪 + console 降级 |
| evaluation/run_e2e_20.py ✅ | e2e 20 题主路径评测 |
| evaluation/run_multidim_eval.py ✅ | 多学科评测（口径定义处） |
| evaluation/METRIC_AUDIT.md ✅ | 四指标公式文档化 |
| evaluation/README.md ✅ | 评测文件索引 |
| docs/审计真相表_P0.md ✅ | 当前可引用口径唯一真相源 |
| docs/index.md ✅ | 文档索引 |
| scripts/measure_comment_coverage.py ✅ | 注释率测量 |
| scripts/build_review_packages.py ✅ | 审查分包生成 |

结构图由 `python scripts/build_structure_map.py` 生成，排除 .venv/.git/temp/review_packages 等。
