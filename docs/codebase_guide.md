# 代码与目录导读

| 路径 | 职责 |
| --- | --- |
| `app.py` | FastAPI 路由、固定问候、WebSocket 协议 |
| `qa_system.py` | 历史读取、缓存、流式问答和保存 |
| `base/config.py` | INI 与环境变量，安全解析来源列表 |
| `base/logger.py` | DevDocsRAG 控制台和文件日志 |
| `storage/db/mysql_client.py` | MySQL 连接、事务与全局 600 条保留 |
| `storage/cache/redis_cache.py` | 缓存 Key、准入、字段校验及故障回退 |
| `storage/cache/fifo.lua` | 原子缓存写入、过期索引清理及 50 条 FIFO |
| `rag_qa/core/history_query.py` | 有界历史、按需改写和结果校验 |
| `rag_qa/core/rag_pipeline.py` | 分类、策略检索、上下文、Judge、生成与引用 |
| `rag_qa/core/vector_store.py` | Milvus、BGE-M3、父块恢复和精排 |
| `rag_qa/core/document_processor.py` | 来源元数据、文档加载及父子块切分 |
| `rag_qa/core/query_classifier.py` | BERT 分类推理与训练基础方法 |
| `rag_qa/core/strategy_selector.py` | 直接、HyDE、子查询、回溯策略选择 |
| `rag_qa/core/prompts.py` | 检索、判定和生成提示词 |
| `rag_qa/document_loaders/` | DOCX、PDF、PPTX、图片与 OCR |
| `rag_qa/text_splitters/` | 中文递归切分 |
| `static/index.html` | 会话、来源过滤、流式答案与引用页面 |

## 数据与模型

`rag_qa/classify_data/devdocs_classify/` 包含分类训练脚本和 train / val / test 数据；`rag_qa/models/` 存放下载模型和训练权重，不分发。分类标签为“通用知识”和“专业咨询”。

`rag_qa/data/<source>_data/` 按四类来源组织文档。目录中的文件不等于评测集合的完整快照，第三方来源与许可见 [NOTICE](../NOTICE.md)。

`eval/fixtures/retrieval_cases.json` 为合成逻辑夹具；`eval/baselines/devdocs_v2_summary_20261126.json` 为聚合评测结果。原始题目证据、完整响应、审阅记录和语料快照不公开。JSON / JSONL 是必要的数据格式，不能按后缀全部排除。

评测工具需要使用者提供获授权的输入和相应服务，详见 [测试与评测](testing_and_evaluation.md)。
