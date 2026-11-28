# DevDocsRAG

面向开发者的技术文档问答系统。围绕 API 用法、配置参数、概念比较和故障排查，将文档检索、上下文管理与来源引用串成完整问答链路。支持 LangChain、Milvus、BGE / FlagEmbedding、Hugging Face Transformers 四类知识来源。

## 核心能力

- **混合检索与精排**：BGE-M3 同时生成 Dense 与 learned Sparse 向量，Milvus 加权融合；恢复父块后使用 BGE-Reranker-Large 精排。
- **多策略检索**：查询分类后选择直接检索、HyDE、子查询或回溯；复杂问题保留原问题分支，并合并各分支证据。
- **历史感知改写**：结合最近五轮对话消解追问，限制历史长度并校验改写结果；独立问题跳过改写，失败回退原问题。
- **证据与引用约束**：Support Judge 判断证据充分、部分或不足；按实际上下文生成编号引用，清理越界编号。
- **Redis 答案缓存**：独立问题精确匹配，只缓存完整且证据充分、引用有效的回答；默认 7 天 TTL、50 条 FIFO，故障回退检索。
- **会话与流式交互**：MySQL 事务保存问答，全局保留最新 600 条；原生页面管理最多 10 个会话，通过 WebSocket 展示流式回答和来源。

## 系统架构

```mermaid
flowchart TD
    UI[静态问答页面] --> API[FastAPI HTTP / WebSocket]
    API --> Greeting{固定问候?}
    Greeting -->|是| Fixed[预设回复]
    Greeting -->|否| QA[问答编排]
    QA --> History[(MySQL 最近五轮)]
    History --> Independent{独立问题?}
    Independent -->|是| Cache[(Redis 精确缓存)]
    Cache -->|命中| Output[答案与引用]
    Cache -->|未命中或故障| Rewrite[按需历史改写]
    Independent -->|否| Rewrite
    Rewrite --> Classify{BERT 查询分类}
    Classify -->|通用知识| General[LLM 无文档回答]
    Classify -->|专业咨询| Strategy[直接 / HyDE / 子查询 / 回溯]
    Strategy --> Hybrid[BGE-M3 Dense + Sparse]
    Hybrid --> Milvus[Milvus WeightedRanker]
    Milvus --> Parent[父块恢复 / Reranker / 正文去重]
    Parent --> Judge[Support Judge]
    Judge --> Generate[证据约束生成 / 引用清理]
    Generate --> Admission{独立问题且完整回答、充分证据、有效引用?}
    Admission -->|是| Store[(Redis TTL / FIFO)]
    Store --> Output
    Admission -->|否| Output
    General --> Output
    Output --> Save[(MySQL 保存问答 / 全局 600 条)]
    Save --> End[WebSocket end]
```

每路默认召回 10 个子块，Dense / Sparse 融合最多返回 20 个。父块精排后，每个分支默认选 7 个；子查询合并结果可能超过 7 个。Judge 默认读取全部选中证据，属于准确性优先配置，需承担更多 Token 和延迟。

## 技术栈

Python 3.10 · FastAPI · OpenAI 兼容 SDK · PyMilvus · BGE-M3 · BGE-Reranker-Large · Transformers / PyTorch · LangChain 文档与提示词组件 · MySQL · Redis · 原生 HTML / CSS / JavaScript。

Dense 与 Sparse 都来自 BGE-M3，当前未使用 BM25。生成服务由配置决定，模板使用 DashScope Qwen，保存的评测使用 DeepSeek。

## 快速开始

需要 Python 3.10、MySQL 8.x、支持 Dense / Sparse 检索的 Milvus、本地模型及一个可用的 OpenAI 兼容模型服务。Redis 服务可选，Python Redis 依赖需要安装。

```bash
git clone https://github.com/Dove-92/DevDocsRAG.git
cd DevDocsRAG
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell：.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cp config.example.ini config.ini
# Windows PowerShell：Copy-Item config.example.ini config.ini
```

启动前：

1. 创建 MySQL 与 Milvus 数据库，模板默认名为 `devdocsrag`，填写连接配置。
2. 下载 BGE-M3、BGE-Reranker-Large、bert-base-chinese，并训练技术文档查询分类器。
3. 使用有权处理的文档准备 Milvus 集合；仓库不包含完整集合或与评测等价的数据快照。
4. 在 `config.ini` 填写模型名、接口地址和密钥。需要缓存时配置 Redis；禁用缓存设 `cache_ttl = 0`。

详细命令见 [部署与配置](docs/setup_and_troubleshooting.md)。

```bash
python app.py
```

访问 [首页](http://127.0.0.1:8081/) 或 [接口文档](http://127.0.0.1:8081/docs)。默认监听 `0.0.0.0:8081`，可用 `HOST`、`PORT` 环境变量覆盖；个人使用可设 `HOST=127.0.0.1`。

## 评测结果

2026-11-26，固定 100 题，使用真实 Milvus、BGE-M3、Reranker 和 DeepSeek `deepseek-flash` 顺序运行 CLI；绕过 Redis、不写正式 MySQL。

| 指标 | 对照配置 | 准确性优先配置 |
| --- | ---: | ---: |
| 核心必答点全部正确 | 74/100 | **89/100**（10 未通过，1 unknown） |
| 实际 Prompt 必答点覆盖，宏平均 n=94 | 66.31% | **91.42%** |
| DirectChildRecall@5，已确认相关集合 n=91 | 0.3324 | 0.3195 |
| DirectChildMRR@10，同上 | 0.4813 | 0.4602 |
| 平均响应 / P95 | 10.86s / 19.20s | 22.27s / 50.76s |
| 批次 API 调用 / Token | 301 / 290,170 | 386 / 1,000,429 |

核心通过只评价必答点，不代表整篇答案或代码无误。题集已用于诊断，不是独立留出验证；两组包含组合差异，没有消融。直接检索指标下降，Token 约增至 3.45 倍。计时不含模型初始化和独立检索诊断，也不代表页面端到端延迟。

[实验条件与指标口径](docs/evaluation_results.md) · [脱敏汇总与证据哈希](eval/baselines/devdocs_v2_summary_20261126.json)。原始证据、语料快照和完整输出因分发条件尚待核对而不公开，汇总不能代替独立重评。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 进程健康响应 |
| GET | `/api/sources` | 可选来源 |
| POST | `/api/create_session` | 创建会话 UUID，空会话不持久化 |
| GET | `/api/sessions` | 已保存会话摘要 |
| GET | `/api/history/{session_id}` | 最近五轮 |
| DELETE | `/api/history/{session_id}` | 删除指定会话记录 |
| POST | `/api/query` | 固定问候；普通问题提示使用流式入口 |
| WS | `/api/stream` | 流式问答 |

WebSocket 请求示例：

```json
{"query":"Milvus 如何创建 Collection？","source_filter":"milvus","session_id":"会话 UUID"}
```

消息顺序为 `start → token* → end`，异常为 `error`；专业问答正常结束可带 `citations`。页面移除会话只操作页面内存，不调用删除接口。

## 项目结构

```text
app.py / qa_system.py          接口与问答编排
base/                          配置与日志
storage/db/                    MySQL 会话持久化
storage/cache/                 Redis 缓存与 FIFO Lua
rag_qa/core/                   检索、改写、证据判定与生成
rag_qa/document_loaders/       PDF、DOCX、PPTX、图片解析
rag_qa/text_splitters/         文档切分
rag_qa/classify_data/          查询分类数据与训练脚本
rag_qa/data/                   文档语料，许可见 NOTICE
eval/                         回归测试、指标工具与实验脚本
static/                       无构建步骤的静态页面
docs/                         架构、部署、技术实现与评测
```

## 文档与测试

- [架构与工作流](docs/architecture_and_workflow.md) · [代码导读](docs/codebase_guide.md)
- [技术实现](docs/technical_implementation.md) · [部署与配置](docs/setup_and_troubleshooting.md)
- [测试与评测](docs/testing_and_evaluation.md) · [评测结果](docs/evaluation_results.md)
- [待完善事项](docs/roadmap.md)

离线测试使用合成夹具和模型桩，不需要运行数据库或付费模型；命令及集成测试条件见测试文档。真实配置、权重、日志、数据库、训练检查点和待核对授权的评测原文均不纳入发布。

## 已知限制

- 无用户认证与会话所有权隔离，适用于个人或可信环境；页面 Markdown HTML 未清理，外部脚本依赖尚未全部固定版本。
- 同步客户端、共享状态与长读连接尚无多用户并发保证；`/health` 不验证模型和数据库是否就绪。
- Judge 有误判和异常回退；引用编号合法不代表语义正确。生成截断或异常时，部分回答仍可能写入历史。
- 最近五轮仅存问答文本，不持久化引用；页面移除会话后，刷新可能重新出现。
- 图片、文件按钮为占位交互，未实现网页上传入库；完整知识库等价重建和干净环境部署尚未完成验证。

## License

根目录 [MIT](LICENSE) 仅适用于本项目有权授权的原创贡献；第三方源码、语料、模型和依赖保留各自许可，来源及许可边界见 [NOTICE](NOTICE.md)。PyMuPDF 的 AGPL／商业许可路线尚待确定。
