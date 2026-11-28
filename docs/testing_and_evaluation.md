# 测试与评测

## 离线回归

在项目根目录、安装项目依赖后执行。以下脚本使用生产方法及合成数据，不启动模型或访问运行中的数据库，不调用付费生成 API。

```bash
python -B -m unittest discover -s eval -p test_context_assembly.py -v
python -B -m unittest discover -s eval -p test_retrieval_pipeline.py -v
python -B -m unittest discover -s eval -p test_retrieval_optimization.py -v
python -B -m unittest discover -s eval -p test_devdocs_evaluation.py -v
python -B eval/test_supportability.py
python -B eval/test_rag_pipeline.py
python -B eval/test_project_consistency.py
python -B eval/devdocs_v2_metrics.py
```

| 测试 | 覆盖 |
| --- | --- |
| test_context_assembly | 同文件父块保留、正文去重、生成上下文和引用状态 |
| test_retrieval_pipeline | 融合深度、SDK 参数、子查询、同分排序、Judge 和 Prompt |
| test_retrieval_optimization | 历史改写、切分参数、诊断检索接口和指标 |
| test_devdocs_evaluation | Recall / MRR / NDCG、父块身份和评分口径 |
| test_supportability | 判定解析、低分处理、流式编号与引用清理 |
| test_rag_pipeline | LLM 字符串 / 生成器、策略回退和空上下文 |
| test_project_consistency | 页面、来源配置及 HTTP / WS 协议 |

`test_devdocs_evaluation` 中两项私有数据检查默认跳过，分别需要显式设置 `DEVDOCS_EVAL_DATASET` / `DEVDOCS_EVAL_CATALOG` 和 `DEVDOCS_EVAL_PROTECTION`。离线通过不能代表真实模型质量。

Supportability、项目一致性和前端测试会保存结果。可设置 `RAG_RESULT_OUT` 指向新的文件，以避免覆盖已有记录。前端为原生页面，无 TypeScript 编译或打包步骤。Node VM 测试执行页面内联脚本，但不等于浏览器验收：

```powershell
$env:DEVDOCS_FRONTEND_OFFLINE = "1"
$env:RAG_RESULT_OUT = "eval/results/frontend_check_new.json"
node eval/test_session_management_frontend.cjs
```

## 集成测试

这些入口需要真实服务，不能与离线测试混称：

| 入口 | 条件与副作用 |
| --- | --- |
| test_session_storage.py | MySQL 隔离测试库，创建表和写入合成会话，最后清理测试库 |
| test_redis_cache.py | Redis 测试命名空间及 MySQL 隔离库；RAG 为桩，不消费生成 API |
| test_session_list_api.py | 对 `session_management_test_server.py` 的隔离数据库接口测试 |
| test_retrieval_integration.py | 真实 Milvus、本地 embedding / reranker / 分类器；LLM 为桩 |
| verify_redis_cache_live.py | 真实服务和模型验证，涉及缓存、会话写入及生成 API |

先阅读入口的服务配置、数据隔离和清理逻辑。不要对运行中的正式问答接口随意运行会写数据的脚本。

## 质量评测

[评测结果](evaluation_results.md) 记录固定 100 题的实验条件；[标注指南](../eval/ANNOTATION_GUIDE.md) 定义证据层级。69 题路径级技术问答集采用不同标签结构，不能与 100 题 v2 的严格子块指标直接合并。

原始 100 题、证据、快照和完整响应不公开。使用自有获授权材料时，先导出当前集合快照、完成标注，再运行：

```bash
python -B eval/snapshot_devdocs_knowledge.py --out-dir eval/results/my_snapshot_new
python -B eval/run_devdocs_evaluation.py --dataset path/to/authorized_dataset.jsonl --catalog eval/results/my_snapshot_new/milvus_catalog.jsonl.gz --out-dir eval/results/my_run_new
```

快照包含 milvus_catalog.jsonl.gz 和 environment.json。运行器禁止 MySQL 写入并绕过 Redis，会调用真实模型 API，保存响应、用量、配置及文件哈希。输入的标注 ID 和正文必须与实时集合一致，输出目录必须不存在。原始输入和快照可能含第三方正文，生成输出不自动获得再分发许可。

`devdocs_evaluation_data.py`、`devdocs_v2_metrics.py`、`score_devdocs_answers.py` 和 `score_devdocs_v2_online.py` 用于验证或评分已保存记录。答案正确性及引用蕴含仍需来源审阅，不能用路径命中代替。
