# DevDocsRAG 评估集标注说明

69 题路径级技术问答集：`eval/devdocs_eval_set_v1.jsonl`（JSONL，每行一条样本）。该文件与 100 题 v1 / v2 的结构和指标不同，不能混用。needs_review=false 表示已有标注，不代表独立人工仲裁。

## 字段说明

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | 样本唯一编号（q001…q069） |
| `query` | string | 用户问题 |
| `type` | string | 问题类型：`api_usage / concept / concept_compare / error_diag / config / version_diff / boundary / no_answer / general` |
| `docset` | string | 所属文档集：`langchain / milvus / bge / transformers / cross_lib / general` |
| `expected_route` | string | 预期路由：`专业咨询`（走 RAG）或 `通用知识`（直接 LLM） |
| `expected_docs` | list[string] | 预期相关文档路径，格式 `"<docset>:<相对路径>"`，例如 `"milvus:site/en/userGuide/xxx.md"` |
| `answer_points` | list[string] | 参考答案要点（判断 Answer Accuracy 用） |
| `citation_criteria` | string | 引用判断依据（判断 Citation Accuracy 用） |
| `needs_review` | bool | `true`=待人工确认；`false`=已有标注 |

## 标注状态区分

- **`needs_review: true`**：尚未完成标注（`expected_docs/answer_points/citation_criteria` 为空或不确定）。
- **`needs_review: false`**：已有标注（含 `type: no_answer` 类——已确认知识库中无相关文档，此时 `expected_docs=[]` 且 `answer_points` 标注为“知识库无相关答案”）。

## expected_docs 填写规则

1. 格式统一为 `"<docset>:<相对路径>"`，路径分隔符用正斜杠 `/`。
2. `<相对路径>` 是相对 `rag_qa/data/<docset>_data/` 的路径，例如：
   - `milvus:site/en/userGuide/search-query-get/full-text-search.md`
   - `langchain:src/oss/langchain/knowledge-base.mdx`
   - `bge:Tutorials/5_Reranking/5.2_BGE_Reranker.ipynb`
   - `transformers:en/pipeline_tutorial.md`
3. **必须确认路径真实存在**。校验方式（相对项目根目录）：
   ```python
   import os
   src, fp = "milvus:site/en/userGuide/xxx.md".split(":", 1)
   full = os.path.join("rag_qa/data", f"{src}_data", fp.replace("/", os.sep))
   print(os.path.exists(full))  # 应为 True
   ```
4. 只填“确实能回答该问题的相关文档”，不要把检索到的无关文档填进去。
5. 无法确定相关性时，保持 `needs_review: true`，不要猜测。

## answer_points 填写规则

1. 列出“参考答案必须覆盖的核心要点”（1～3 条短句）。
2. 用于规则化 Answer Accuracy（检查答案是否覆盖要点），不要求逐字匹配。
3. `type: no_answer` 样本填 `["知识库中无相关答案"]`。

## citation_criteria 填写规则

1. 描述“正确的引用应满足的条件”，例如：`引用应指向 pipeline_tutorial.md`。
2. 用于 Citation Accuracy 规则检查：判断 `last_citations` 的 `file_path` 是否满足该条件、是否真实支撑答案。

## 标注流程建议

1. 对每条 `needs_review: true` 样本，先跑真实检索（`vector_store.hybrid_search_with_rerank` 或后续的 `retrieve_top_k`）拿候选 `file_path`。
2. 打开候选文件核对内容是否确实能回答该问题。
3. 相关则填入 `expected_docs`，并补 `answer_points` / `citation_criteria`，把 `needs_review` 改为 `false`。
4. 检索不到相关文档的，若确认知识库确实无答案，标为 `type: no_answer`、`expected_docs: []`、`needs_review: false`；否则保持 `needs_review: true`。

## 100 题 v2 的证据层级

原始 100 题、证据文本和完整审阅因来源及分发条件待核对，仅本地保留。公开的是指标工具、合成逻辑夹具和脱敏聚合结果，不提供可独立重评的完整数据包。

| 层级 | 判断单位与要求 |
| --- | --- |
| DirectChild | 子块自身能完整支持至少一个必答点；同文件、同主题不自动判相关 |
| ParentEntry | 子块可恢复到含必答证据的真实父块，不冒充子块直接支持 |
| Prompt | 本轮实际生成输入中的知识库片段，按必答点复核覆盖，不用历史助手回答补证据 |
| Answer core | 所有必答点均正确；不表示全部附加断言或代码正确 |
| Citation entailment | 具体断言与其显式编号来源的支持关系，不以合法编号或同主题代替 |

父块身份使用 source、file_path、parent_id 和 parent_content 的 SHA256；仅 parent_id 不是全局唯一身份。内容哈希只作校验，不冒充 Milvus 主键。必答点和可选点分开；完整 / 部分支持可用于分级 NDCG，不能因命中可选点抵充必答点。

无法确认的候选或条件冲突保留 unknown。Direct 无自足正子块时记 N/A，不强记 0 或成功；父块和 Prompt 仍应评价。候选池不穷尽全库，需说明已判定范围和未知位置。

原 70 / 30 划分虽保留，测试题已用于诊断，不能再称独立留出；当前为助手单轮来源复核，无独立多人仲裁。v1 到 v2 的标签与口径变化不证明模型提升。最终真实运行的条件、分母和限制见 [评测说明](../docs/evaluation_results.md)。

公开合成夹具只验证算法和状态传递，不是对原始 gold 或真实模型质量的替代。任何后续数据公开需单独核对原始来源、快照版本和再分发要求。
