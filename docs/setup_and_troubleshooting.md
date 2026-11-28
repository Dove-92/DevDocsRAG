# 部署与配置

## 环境

使用 Python 3.10、MySQL 8.x、支持 Dense / Sparse 混合检索的 Milvus，以及可用的 OpenAI 兼容模型服务。保存的实验环境使用 Windows、RTX 3060 Laptop、Milvus 2.4.4、PyMilvus 2.5.4；这不代表全部平台组合已验证。依赖版本见 [requirements.txt](../requirements.txt)。

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell：.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cp config.example.ini config.ini
# Windows PowerShell：Copy-Item config.example.ini config.ini
```

PyTorch wheel 需要匹配平台和驱动。OCR、分类训练及模型推理依赖均在清单中；干净环境全流程安装尚未完成验证。

## 配置

`config.ini` 为本地私有文件。数据库连接与模型密钥支持下表环境变量覆盖；模型名称和 API 地址从 INI 读取。

| INI 区段 | 字段 | 环境变量 |
| --- | --- | --- |
| mysql | host / user / password / database | MYSQL_HOST / MYSQL_USER / MYSQL_PASSWORD / MYSQL_DATABASE |
| milvus | host / port / database_name / collection_name | MILVUS_HOST / MILVUS_PORT / MILVUS_DATABASE_NAME / MILVUS_COLLECTION_NAME |
| llm | dashscope_api_key | DASHSCOPE_API_KEY |
| redis | host / port / password / db | REDIS_HOST / REDIS_PORT / REDIS_PASSWORD / REDIS_DB |
| redis | cache_ttl / cache_namespace / cache_kb_version | REDIS_CACHE_TTL / REDIS_CACHE_NAMESPACE / REDIS_CACHE_KB_VERSION |
| HTTP | 不在 INI 中 | HOST / PORT |

`llm.model`、`llm.dashscope_base_url`、`llm.dashscope_api_key` 分别是模型名、兼容接口地址及匹配的密钥。模板使用 DashScope `qwen-plus`。评测配置使用 `deepseek-flash` 和 `https://api.deepseek.com`；需自行确认服务可用性及账户权限。环境中的 `DASHSCOPE_API_KEY` 优先于文件，不要打印密钥排查。

模板和代码缺省值一致：父 / 子 / overlap = 1200 / 300 / 50 字符，K=10、M=7、相关性阈值 0.2、Judge 开启，`support_judge_max_chars=0` 表示判定全文。`valid_sources` 为四类来源的列表字面量，用 `ast.literal_eval` 解析。

Redis 密码可留空；`cache_ttl=0` 禁用缓存，默认 604800 秒、50 条 FIFO。更新原集合的内容后提升 `cache_kb_version`。日志写入 `logs/app.log`。

## 模型与查询分类器

在项目根目录执行：

```bash
huggingface-cli download BAAI/bge-m3 --local-dir rag_qa/models/bge-m3
huggingface-cli download BAAI/bge-reranker-large --local-dir rag_qa/models/bge-reranker-large
huggingface-cli download google-bert/bert-base-chinese --local-dir rag_qa/models/bert-base-chinese
python rag_qa/classify_data/devdocs_classify/train_classifier.py
```

训练数据 train / val / test 为 272 / 58 / 59 条。训练脚本读取 train 与 val，保存到 `rag_qa/models/bert_query_classifier_devdocs`，会更新该目录中的模型；运行服务前应准备训练完成的分类器。权重不随仓库分发，上游许可见 [NOTICE](../NOTICE.md)。

## MySQL

使用管理员客户端创建配置指定的数据库，模板为：

```sql
CREATE DATABASE IF NOT EXISTS devdocsrag CHARACTER SET utf8mb4;
```

应用账户需具备建表、查询、插入和删除权限。`IntegratedQASystem.init_conversation_table` 在启动时创建 `conversations` 表。

正常保存通过独立写连接、数据库命名锁和事务插入并裁剪，全表只保留最新 600 条问答。最近五轮是上下文读取窗口，不是存储上限。请使用专用数据库。

## Milvus 与知识库

数据库必须预先存在，集合由 `VectorStore` 创建或加载。使用配置对应的实例创建数据库，例如：

```python
from pymilvus import connections, db
connections.connect(alias="default", host="127.0.0.1", port="19530")
if "devdocsrag" not in db.list_database():
    db.create_database("devdocsrag")
```

将获授权文档放到 `rag_qa/data/<source>_data/`，来源可为 langchain、milvus、bge、transformers。在 `config.ini` 设置目标数据库及集合后，可在项目根目录通过现有入口入库：

```python
from pathlib import Path
from base.config import Config
from rag_qa.core.document_processor import process_documents
from rag_qa.core.vector_store import VectorStore

cfg = Config()
store = VectorStore()
for source in cfg.VALID_SOURCES:
    directory = Path(cfg.DATA_DIR) / f"{source}_data"
    if directory.is_dir():
        store.add_documents(process_documents(str(directory)))
```

该代码会写入配置指定的集合，请为初次验证使用新的集合名。子块正文 MD5 是 upsert 主键，相同正文可能覆盖来源和父块关联；遍历顺序影响 `parent_id`。PPTX 解析基于 python-pptx，二进制 `.ppt` 需要先转换为 `.pptx`。

仓库不含完整生产集合或固定版本快照，无法据此等价重建评测环境。文档集合规模和各统计口径见 [评测说明](evaluation_results.md)。

## 启动

```bash
python app.py
```

个人本地使用可先在 PowerShell 设置：

```powershell
$env:HOST = "127.0.0.1"
$env:PORT = "8081"
python app.py
```

访问 [首页](http://127.0.0.1:8081/)、[健康接口](http://127.0.0.1:8081/health) 和 [Swagger](http://127.0.0.1:8081/docs)。启动会连接 MySQL、Milvus 并加载模型，`/health` 不能证明全部依赖就绪。

## 排错与边界

| 症状 | 核查 |
| --- | --- |
| 模型加载失败 | 三个基座模型与微调分类器目录、可用内存、依赖版本 |
| MySQL 失败 | 数据库存在、连接配置、密码及建表权限 |
| Milvus 失败 | 地址、数据库名、集合和 Sparse 检索支持 |
| 缓存无命中 | 是否独立问题、正常 stop、sufficient、有效引用和相同版本条件 |
| Redis 不可用 | 自动回退 RAG；连接和读写超时仍会增加开销 |
| 知识库更新后答案未变 | 提升 cache_kb_version 或使用新的命名空间 |
| 会话移除后刷新恢复 | 页面移除不删除 MySQL 记录 |
| 请求耗时长 | 子查询父块并集、全文 Judge 和生成 Token |

没有认证、会话所有权隔离、完整 Markdown 清理或并发保证；仅适合可信环境。未完成项见 [待完善事项](roadmap.md)。
