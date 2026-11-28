"""运行冻结测试集的当前 RAG 基线；不接入 Redis/MySQL 写入，不改变检索或生成参数。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from devdocs_evaluation_data import (annotation_parent_key, latency_stats, load_catalog,
                                     load_jsonl, parent_key, ranked_metrics, validate_dataset)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recompute_metrics(samples, responses, final_k=2):
    """只用固定标签和已经保存的真实排名计算指标，不重跑模型或检索。"""
    gold = {s["id"]: s for s in samples}
    records = []
    for response in responses:
        row = dict(response)
        sample = gold[row["id"]]
        top = row["uniform_top10"]
        parents = {annotation_parent_key(p) for p in sample["relevant_documents"]}
        row["uniform_child"] = ranked_metrics([r["id"] for r in top], sample["relevant_chunk_ids"])
        row["uniform_parent"] = ranked_metrics(list(dict.fromkeys(parent_key(r) for r in top)), parents)
        row["uniform_file"] = ranked_metrics([(r["source"], r["file_path"]) for r in top],
                                               {(p[0], p[1]) for p in parents})
        row["actual_context_parent"] = ranked_metrics([tuple(p) for p in row["context_parent_keys"]], parents,
                                                       recall_k=final_k, ranking_k=final_k)
        records.append(row)
    return records


def summarize(records):
    result = {"attempted": len(records), "completed": sum(r["generation_complete"] for r in records)}
    for scope, subset in [("all", records)] + [("split:" + k, [r for r in records if r["split"] == k])
                                               for k in ("dev", "test")] + [
            ("category:" + k, [r for r in records if r["category"] == k])
            for k in dict.fromkeys(r["category"] for r in records)]:
        metrics = {}
        for stage in ("uniform_child", "uniform_parent", "uniform_file", "actual_context_parent"):
            metrics[stage] = {}
            keys = list(subset[0][stage]) if subset else []
            for key in keys:
                values = [r[stage][key] for r in subset if r[stage][key] is not None]
                metrics[stage][key] = sum(values) / len(values) if values else None
            recall_key = next((key for key in keys if key.startswith("recall_at_")), None)
            metrics[stage]["n"] = sum(r[stage][recall_key] is not None for r in subset) if recall_key else 0
        calls = [call for row in subset for call in row["api_calls"]]
        usages = [call["usage"] for call in calls if call.get("usage")]
        metrics.update(n=len(subset), response=latency_stats([r["response_ms"] for r in subset]),
                       uniform_retrieval=latency_stats([r["uniform_retrieval_ms"] for r in subset]),
                       actual_retrieval=latency_stats([sum(x["elapsed_ms"] for x in r["actual_routes"])
                                                      for r in subset if r["actual_routes"]]),
                       api_calls=len(calls), http_requests=sum(c["http_requests"] for c in calls),
                       usage_reported_calls=len(usages),
                       tokens={key: sum(u.get(key, 0) or 0 for u in usages)
                               for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
                       cost=None, cost_reason="No verified account-specific unit prices or billing export",
                       general_route_count=sum(r.get("route") == "通用知识" for r in subset))
        result[scope] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval/datasets/devdocs_testset_v1.jsonl")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    catalog, samples = load_catalog(args.catalog), load_jsonl(args.dataset)
    is_v2 = bool(samples and samples[0].get("schema_version") == 2)
    if is_v2:
        from devdocs_v2_metrics import validate_v2, score_retrieval, summarize_v2
        validate_v2(samples, catalog)
    else:
        validate_dataset(samples, catalog)
    if args.limit is not None:
        samples = samples[:args.limit]
    # 与既有服务启动方式一致，仅在评测子进程使用 ini 中的 Key。
    inherited_key = os.environ.pop("DASHSCOPE_API_KEY", None)
    from base.config import Config
    from qa_system import IntegratedQASystem
    from base.logger import logger
    from openai import OpenAI
    from pymilvus import MilvusClient
    from rag_qa.core.vector_store import VectorStore
    from rag_qa.core.rag_pipeline import RAGSystem
    from storage.cache.redis_cache import RedisAnswerCache
    from storage.db.mysql_client import MySQLClient
    cfg = Config()
    secrets = [x for x in (inherited_key, cfg.DASHSCOPE_API_KEY) if x]
    def clean(value):
        value = str(value)
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        return value
    class SecretFilter(logging.Filter):
        def filter(self, record):
            record.msg, record.args = clean(record.getMessage()), ()
            return True
    for handler in logger.handlers:
        handler.addFilter(SecretFilter())
    def forbidden(*a, **kw):
        raise AssertionError("Evaluation must bypass Redis and MySQL writes")
    RedisAnswerCache.get = RedisAnswerCache.store = forbidden
    MySQLClient.__init__ = MySQLClient.save_conversation = forbidden
    # 防止 VectorStore 的既有初始化分支意外创建缺失 Collection。
    class ReadOnlyVectorStore(VectorStore):
        def _create_or_load_collection(self):
            if not self.client.has_collection(self.collection_name):
                raise RuntimeError("Baseline collection missing; creation is forbidden")
            self.client.load_collection(self.collection_name)
    control = MilvusClient(uri=f"http://{cfg.MILVUS_HOST}:{cfg.MILVUS_PORT}", db_name=cfg.MILVUS_DATABASE_NAME)
    assert control.has_collection(cfg.MILVUS_COLLECTION_NAME)
    before_stats = control.get_collection_stats(cfg.MILVUS_COLLECTION_NAME)
    # 对所有标注 ID 做实时只读验证，不仅检查离线快照。
    annotated = sorted({key for sample in samples for key in
                        ([e["child_chunk_id"] for e in sample["evidence"]] if is_v2 else sample["relevant_chunk_ids"])})
    for start in range(0, len(annotated), 256):
        ids = annotated[start:start+256]
        live = control.get(cfg.MILVUS_COLLECTION_NAME, ids=ids,
                           output_fields=["text", "parent_id", "parent_content", "source", "file_path"])
        assert {r["id"] for r in live} == set(ids), "Annotation ID no longer exists"
        assert all(parent_key(r) == parent_key(catalog[r["id"]]) and r["text"] == catalog[r["id"]]["text"]
                   for r in live), "Annotated evidence drifted"
    protected_names = ["config.ini", "base/config.py", "qa_system.py", "rag_qa/core/vector_store.py",
                       "rag_qa/core/rag_pipeline.py", "rag_qa/core/history_query.py", "rag_qa/core/prompts.py",
                       "rag_qa/core/strategy_selector.py", "storage/cache/redis_cache.py", "storage/cache/fifo.lua",
                       "storage/db/mysql_client.py"]
    protected_names += [str(args.dataset.resolve()), str(args.catalog.resolve())]
    protected = {name: digest(ROOT / name) for name in protected_names}
    manifest = {"dataset_sha256": digest(args.dataset), "n": len(samples),
                "collection": cfg.MILVUS_COLLECTION_NAME, "database": cfg.MILVUS_DATABASE_NAME,
                "collection_before": before_stats, "annotated_live_ids_verified": len(annotated),
                "protected_before": protected, "redis_bypassed": True, "mysql_writes_forbidden": True,
                "config": {k: getattr(cfg, k) for k in ("LLM_MODEL", "DASHSCOPE_BASE_URL", "PARENT_CHUNK_SIZE",
                    "CHILD_CHUNK_SIZE", "CHUNK_OVERLAP", "RETRIEVAL_K", "CANDIDATE_M", "RELEVANCE_THRESHOLD",
                    "SUPPORT_JUDGE", "SUPPORT_JUDGE_MAX_CHARS", "REDIS_CACHE_TTL")},
                "measurement": "Sequential CLI RAG; model setup and uniform diagnostic retrieval excluded from response latency; no HTTP/WS throttling"}
    def save(name, data):
        serialized = json.dumps(data, ensure_ascii=False, indent=2, default=str)
        assert not any(secret in serialized for secret in secrets)
        (args.out_dir / name).write_text(serialized, encoding="utf-8")
    save("manifest.json", manifest)
    setup_start = time.perf_counter()
    vs = ReadOnlyVectorStore()
    # 复用原样流式模型适配器，不执行集成系统初始化或 query 会话保存逻辑。
    qa = IntegratedQASystem.__new__(IntegratedQASystem)
    qa.config, qa.logger = cfg, logger
    qa.client = OpenAI(api_key=cfg.DASHSCOPE_API_KEY, base_url=cfg.DASHSCOPE_BASE_URL)
    rag = RAGSystem(vs, qa.call_dashscope)
    current, active_call = {}, [None]
    def instrument(client, kind):
        original = client.chat.completions.create
        def on_request(request):
            if active_call[0] is not None:
                active_call[0]["http_requests"] += 1
        client._client.event_hooks.setdefault("request", []).append(on_request)
        def create(**kwargs):
            prompt = kwargs["messages"][-1]["content"]
            phase = ("strategy" if kind == "strategy" else "generation" if "**上下文**:" in prompt else "rewrite" if "历史感知检索问题改写器" in prompt
                     else "support_judge" if "检索证据充分性判定器" in prompt
                     else "retrieval_expansion" if "假设答案:" in prompt or "子查询:" in prompt or "简化" in prompt
                     else "generation")
            call = {"phase": phase, "requested_model": kwargs["model"], "http_requests": 0}
            if is_v2:
                call["input_messages"] = kwargs["messages"]
            current["api_calls"].append(call)
            start = time.perf_counter()
            # 只加 usage 遥测，不改变模型、采样、输出长度、超时或重试参数。
            if kwargs.get("stream"):
                kwargs["stream_options"] = dict(kwargs.get("stream_options", {}), include_usage=True)
            active_call[0] = call
            try:
                response = original(**kwargs)
            except Exception as exc:
                call.update(error_type=type(exc).__name__, status_code=getattr(exc, "status_code", None),
                            error=clean(exc), elapsed_ms=(time.perf_counter()-start)*1000)
                active_call[0] = None
                raise
            if not kwargs.get("stream"):
                call.update(response_model=response.model,
                            usage=response.usage.model_dump() if response.usage else None,
                            finish_reason=response.choices[0].finish_reason,
                            elapsed_ms=(time.perf_counter()-start)*1000)
                active_call[0] = None
                return response
            def stream():
                try:
                    for chunk in response:
                        call["response_model"] = chunk.model
                        if chunk.usage:
                            call["usage"] = chunk.usage.model_dump()
                        for choice in chunk.choices:
                            if choice.finish_reason:
                                call["finish_reason"] = choice.finish_reason
                        yield chunk
                except Exception as exc:
                    call.update(error_type=type(exc).__name__, error=clean(exc))
                    raise
                finally:
                    call["elapsed_ms"] = (time.perf_counter()-start)*1000
                    active_call[0] = None
            return stream()
        client.chat.completions.create = create
    instrument(qa.client, "main")
    instrument(rag.strategy_selector.client, "strategy")
    original_hybrid = vs.client.hybrid_search
    def hybrid(**kwargs):
        result = original_hybrid(**kwargs)
        if current.get("stage") == "rag":
            current["hybrid_lists"].append(result[0])
        return result
    vs.client.hybrid_search = hybrid
    original_route = vs.hybrid_search_with_rerank
    def route(query, *a, **kw):
        start = time.perf_counter()
        result = original_route(query, *a, **kw)
        current["actual_routes"].append({"query": query, "elapsed_ms": (time.perf_counter()-start)*1000,
                                         "parent_keys": [list(parent_key(dict(d.metadata, page_content=d.page_content))) for d in result]})
        return result
    vs.hybrid_search_with_rerank = route
    classifier = rag.query_classifier.predict_category
    def classify(query):
        result = classifier(query)
        current["route"] = result
        return result
    rag.query_classifier.predict_category = classify
    # 无模型 API 的固定预热，不计入逐题耗时或结果。
    current.update(api_calls=[], stage="warmup")
    vs.retrieve_top_k("Milvus HNSW", k=cfg.RETRIEVAL_K)
    manifest["setup_ms"] = (time.perf_counter()-setup_start)*1000
    save("manifest.json", manifest)
    records = []
    with (args.out_dir / "responses.jsonl").open("x", encoding="utf-8", buffering=1) as output:
        for sample in samples:
            current.clear()
            current.update(id=sample["id"], question=sample["question"], category=sample["category"],
                           split=sample["split"], api_calls=[], actual_routes=[], hybrid_lists=[], stage="rag")
            rag.last_citations, rag.last_context_docs, rag.last_support_verdict = [], [], None
            qa._last_llm_complete = False
            start = time.perf_counter()
            try:
                answer = "".join(rag.generate_answer(sample["question"], source_filter=None, history=sample["history"]))
                current.update(answer=answer, citations=rag.last_citations,
                               query_rewrite=rag.last_query_rewrite, support_verdict=rag.last_support_verdict,
                               generation_complete=qa._last_llm_complete)
            except Exception as exc:
                current.update(answer="", citations=[], generation_complete=False,
                               error_type=type(exc).__name__, error=clean(exc))
            current["response_ms"] = (time.perf_counter()-start)*1000
            # 统一检索层诊断独立运行；不强迫端到端分类器或策略选择走不同分支。
            retrieval_query = (rag.last_query_rewrite or {}).get("retrieval_query", sample["question"])
            current["stage"] = "uniform_retrieval"
            start = time.perf_counter()
            top = vs.retrieve_top_k(retrieval_query, k=cfg.RETRIEVAL_K)
            current["uniform_retrieval_ms"] = (time.perf_counter()-start)*1000
            current["uniform_top10"] = top
            if not is_v2:
                parent_rank = list(dict.fromkeys(parent_key(row) for row in top))
                gold_parents = {annotation_parent_key(p) for p in sample["relevant_documents"]}
                current["uniform_child"] = ranked_metrics([row["id"] for row in top], sample["relevant_chunk_ids"])
                current["uniform_parent"] = ranked_metrics(parent_rank, gold_parents)
            used_files = {(c["source"], c["file_path"]) for c in current["citations"]}
            context_keys = [parent_key(dict(d.metadata, page_content=d.page_content)) for d in rag.last_context_docs
                            if (d.metadata.get("source"), d.metadata.get("file_path")) in used_files]
            current["context_parent_keys"] = [list(key) for key in context_keys]
            if not is_v2:
                current["actual_context_parent"] = ranked_metrics(context_keys, gold_parents)
            current.pop("stage")
            record = json.loads(json.dumps(current, default=str))
            if is_v2:
                record["v2_retrieval"] = score_retrieval(sample, record)
            else:
                record = recompute_metrics([sample], [record], cfg.CANDIDATE_M)[0]
            serialized = json.dumps(record, ensure_ascii=False)
            assert not any(secret in serialized for secret in secrets)
            output.write(serialized + "\n")
            records.append(record)
            print(f"{len(records)}/{len(samples)} {sample['id']} complete={record['generation_complete']} calls={len(record['api_calls'])} response_ms={record['response_ms']:.0f}", flush=True)
            save("summary.json", summarize_v2(records) if is_v2 else summarize(records))
            if any(call.get("status_code") in (401, 403) for call in record["api_calls"]):
                manifest["stopped_reason"] = "API authentication/permission error; remaining cases not run"
                break
    manifest.update(collection_after=control.get_collection_stats(cfg.MILVUS_COLLECTION_NAME),
                    protected_after={name: digest(ROOT / name) for name in protected},
                    dataset_sha256_after=digest(args.dataset), completed_cases=len(records))
    manifest["protected_unchanged"] = manifest["protected_after"] == protected
    manifest["dataset_unchanged"] = manifest["dataset_sha256_after"] == manifest["dataset_sha256"]
    save("manifest.json", manifest)
    assert manifest["protected_unchanged"] and manifest["dataset_unchanged"]
    print("FINISHED", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
