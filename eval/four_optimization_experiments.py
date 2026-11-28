"""四项有界对照实验；每次输出新目录，不修改生产配置或已有 Collection。"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def distribution(values):
    import numpy as np
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": min(values), "max": max(values),
            "mean": statistics.mean(values),
            **{f"p{p}": float(np.percentile(values, p)) for p in (25, 50, 75, 90, 95, 99)}}


def fixed_samples():
    path = ROOT / "eval/devdocs_eval_set_v1.jsonl"
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [s for s in samples if not s["needs_review"] and s["expected_docs"]]


def retrieval_metrics(top, expected):
    keys = [f"{x['source']}:{x['file_path']}" for x in top]
    expected = set(expected)
    ranks = [i + 1 for i, key in enumerate(keys[:10]) if key in expected]
    return {"recall5": bool(expected.intersection(keys[:5])),
            "mrr10": 1 / ranks[0] if ranks else 0,
            "document_coverage5": len(expected.intersection(keys[:5])) / len(expected),
            "keys": keys}


def summarize(rows):
    return {"n": len(rows), **{key: statistics.mean(r[key] for r in rows)
                               for key in ("recall5", "mrr10", "document_coverage5", "elapsed_ms")}}


def analyze(out):
    import logging
    import re
    from base.config import Config
    from rag_qa.core.document_processor import load_document_from_directory, split_documents
    from base.logger import logger
    logger.setLevel(logging.ERROR)
    cfg = Config()
    docs, files, by_source = [], [], {}
    for source in cfg.VALID_SOURCES:
        print(f"Loading {source}", flush=True)
        directory = ROOT / "rag_qa/data" / f"{source}_data"
        loaded = load_document_from_directory(str(directory))
        docs.extend(loaded)
        by_source[source] = distribution([len(d.page_content) for d in loaded])
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                content = path.read_bytes()
                files.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                              "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)})
    snapshot = [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]
    dump(out / "documents.json", snapshot)
    chunks = split_documents(docs, 1200, 300, 50)
    parents = {(c.metadata["parent_id"], c.metadata["parent_content"]) for c in chunks}
    child_counts = Counter(c.metadata["parent_id"] for c in chunks)
    blocks = [len(p.strip()) for d in docs for p in re.split(r"\n\s*\n", d.page_content) if p.strip()]
    analysis = {"files": files, "loaded_by_source": by_source,
                "loaded_lengths": distribution([len(d.page_content) for d in docs]),
                "paragraph_lengths": distribution(blocks),
                "baseline": {"parents": len(parents), "children": len(chunks),
                             "parent_lengths": distribution([len(p[1]) for p in parents]),
                             "child_lengths": distribution([len(c.page_content) for c in chunks]),
                             "children_per_parent": distribution(list(child_counts.values())),
                             "child_text_unique_ids": len({hashlib.md5(c.page_content.encode()).hexdigest() for c in chunks}),
                             "parents_over_1200": sum(len(p[1]) > 1200 for p in parents),
                             "children_over_300": sum(len(c.page_content) > 300 for c in chunks)},
                "eval_sha256": hashlib.sha256((ROOT / "eval/devdocs_eval_set_v1.jsonl").read_bytes()).hexdigest(),
                "eval_n": len(fixed_samples())}
    dump(out / "analysis.json", analysis)
    print(json.dumps({k: v for k, v in analysis.items() if k != "files"}, ensure_ascii=False), flush=True)


def history_cases():
    """仅补充五类代表场景；标签来自本地文档，不混入固定单轮集。"""
    hnsw = [{"question": "Milvus 的 HNSW 索引是什么？", "answer": "一种图索引，有 M、efConstruction 等参数。"}]
    hnsw_doc = ["milvus:site/en/userGuide/indexes/floating-vector/hnsw.md"]
    tokenizer_doc = ["transformers:en/main_classes/tokenizer.md"]
    return [
        {"id": "h_independent", "query": "Milvus HNSW 的 M 参数有什么作用？", "history": [], "expected_docs": hnsw_doc},
        {"id": "h_followup", "query": "它的 M 参数有什么作用？", "history": hnsw, "expected_docs": hnsw_doc},
        {"id": "h_multiturn", "query": "那它调大后会怎样影响内存？", "history": hnsw + [
            {"question": "它的 M 参数有什么作用？", "answer": "M 控制图中每个节点的最大连接数。"}], "expected_docs": hnsw_doc},
        {"id": "h_switch", "query": "Transformers 的 tokenizer 怎么用？", "history": hnsw, "expected_docs": tokenizer_doc},
        {"id": "h_interference", "query": "它的 M 参数有什么作用？", "history": [
            {"question": "Transformers 的 tokenizer 怎么用？", "answer": "用于分词和编码。"}] + hnsw, "expected_docs": hnsw_doc},
    ]


def run_live(out, snapshot, skip_chunks=False):
    import copy
    import logging
    import math
    from types import SimpleNamespace
    import numpy as np
    from langchain_core.documents import Document
    from openai import OpenAI
    import pymilvus
    from pymilvus import MilvusClient, WeightedRanker, RRFRanker
    from base.config import Config
    from base.logger import logger
    from rag_qa.core.document_processor import split_documents
    from rag_qa.core.history_query import rewrite_query
    from rag_qa.core.vector_store import VectorStore
    cfg = Config()
    logger.setLevel(logging.ERROR)
    client = MilvusClient(uri=f"http://{cfg.MILVUS_HOST}:{cfg.MILVUS_PORT}",
                          db_name=cfg.MILVUS_DATABASE_NAME, timeout=30)
    if not client.has_collection(cfg.MILVUS_COLLECTION_NAME):
        raise RuntimeError("基线 Collection 不存在，禁止创建替代基线")
    stats_before = client.get_collection_stats(cfg.MILVUS_COLLECTION_NAME)
    dump(out / "environment.json", {"sdk": pymilvus.__version__, "server": client.get_server_version(),
                                    "baseline_collection": cfg.MILVUS_COLLECTION_NAME,
                                    "stats_before": stats_before,
                                    "baseline_config_sha256": hashlib.sha256((ROOT / "config.ini").read_bytes()).hexdigest()})
    vs = VectorStore()
    samples = fixed_samples()
    api = OpenAI(api_key=cfg.DASHSCOPE_API_KEY, base_url=cfg.DASHSCOPE_BASE_URL,
                 timeout=30, max_retries=0)
    api_calls = []
    api_blocked = None

    def llm(prompt):
        nonlocal api_blocked
        if api_blocked:
            raise RuntimeError(f"先前 API 已被拒绝，停止重复请求: {api_blocked}")
        t = time.perf_counter()
        try:
            response = api.chat.completions.create(model=cfg.LLM_MODEL, temperature=0,
                messages=[{"role": "system", "content": "你是 DevDocsRAG 技术文档智能问答助手，请严格依据提供的上下文回答，不要编造 API、参数或版本行为。"},
                          {"role": "user", "content": prompt}], max_tokens=800)
        except Exception as exc:
            error = {"error_type": type(exc).__name__, "status_code": getattr(exc, "status_code", None),
                     "reason": str(exc)[:500], "elapsed_ms": (time.perf_counter() - t) * 1000}
            api_calls.append(error)
            if error["status_code"] in (401, 403, 429):
                api_blocked = error["error_type"]
            if not (out / "api_failure.json").exists():
                dump(out / "api_failure.json", error)
            raise
        api_calls.append({"elapsed_ms": (time.perf_counter() - t) * 1000,
                          "usage": response.usage.model_dump() if response.usage else None,
                          "finish_reason": response.choices[0].finish_reason})
        return response.choices[0].message.content

    # 冻结每题的 BGE-M3 查询向量和两路 Top-10，不为每个融合组重复编码。
    embeddings, routes, baseline_top, baseline_rows = {}, [], {}, []
    vs.retrieve_top_k("Milvus HNSW", k=10)
    for sample in samples:
        q = sample["query"]
        t = time.perf_counter()
        e = vs.embedding_function([q])
        embed_ms = (time.perf_counter() - t) * 1000
        embeddings[sample["id"]] = e
        sparse = e["sparse"][[0]]
        two = {}
        for name, vector in (("dense", np.asarray(e["dense"][0], dtype=np.float32)),
                             ("sparse", {int(i): float(v) for i, v in zip(sparse.indices, sparse.data)})):
            t = time.perf_counter()
            two[name] = client.search(collection_name=vs.collection_name,
                data=[vector], anns_field=f"{name}_vector", limit=10,
                search_params=({"metric_type": "IP", "param": {"nprobe": 10}} if name == "dense"
                               else {"metric_type": "IP", "params": {}}),
                output_fields=["source", "file_path"])[0]
            two[name + "_ms"] = (time.perf_counter() - t) * 1000
        dense_ids = {h["id"] for h in two["dense"]}
        sparse_ids = {h["id"] for h in two["sparse"]}
        two.update(id=sample["id"], embedding_ms=embed_ms,
                   overlap=len(dense_ids & sparse_ids), union=len(dense_ids | sparse_ids))
        routes.append(two)
    dump(out / "routes.json", routes)
    normalize = lambda v: 0.5 + math.atan(v) / math.pi
    spreads = {}
    for route in ("dense", "sparse"):
        raw = [h["distance"] for r in routes for h in r[route]]
        gaps = [np.percentile([normalize(h["distance"]) for h in r[route]], 90)
                - np.percentile([normalize(h["distance"]) for h in r[route]], 10) for r in routes]
        spreads[route] = {"raw": distribution(raw), "normalized": distribution([normalize(v) for v in raw]),
                          "median_p90_p10": float(np.median(gaps)),
                          "retrieval": summarize([{**retrieval_metrics([h["entity"] for h in r[route]], s["expected_docs"]),
                                                    "elapsed_ms": r[route + "_ms"]} for r, s in zip(routes, samples)])}
    # 用无标签的归一化分数离散度平衡贡献；仅确定这一组替代权重，不做网格搜索。
    dgap, sgap = (spreads[n]["median_p90_p10"] for n in ("dense", "sparse"))
    if min(dgap, sgap) <= 0:
        raise RuntimeError("分数离散度为零，无法有依据地确定替代权重")
    inv = [1 / dgap, 1 / sgap]
    weights = [round(v / max(inv), 4) for v in inv]
    rankers = [("weighted_baseline", WeightedRanker(1.0, 0.7)),
               ("weighted_alternative", WeightedRanker(*weights)), ("rrf", RRFRanker(k=60))]
    fusion = {}
    # 每题轮换三组执行顺序；相同向量/每路10/融合10/Collection，不重复查询编码。
    fusion_rows = {name: [] for name, _ in rankers}
    for i, s in enumerate(samples):
        for name, ranker in rankers[i % 3:] + rankers[:i % 3]:
            times = []
            for _ in range(3):
                t = time.perf_counter()
                top = vs.retrieve_top_k(s["query"], k=10, ranker=ranker,
                                        query_embeddings=embeddings[s["id"]])
                times.append((time.perf_counter() - t) * 1000)
            row = {"id": s["id"], **retrieval_metrics(top, s["expected_docs"]),
                   "elapsed_ms": statistics.median(times), "search_ms_runs": times}
            fusion_rows[name].append(row)
            if name == "weighted_baseline":
                baseline_top[s["id"]] = top
                baseline_rows.append(row)
    for name, rows in fusion_rows.items():
        fusion[name] = {"summary": summarize(rows), "rows": rows}
    dump(out / "fusion.json", {"distributions": spreads, "alternative_weights": weights,
                               "overlap": distribution([r["overlap"] for r in routes]), "groups": fusion})
    print("Fusion complete", flush=True)

    history_rows = []
    for s in history_cases():
        for key in s["expected_docs"]:
            source, path = key.split(":", 1)
            if not (ROOT / "rag_qa/data" / f"{source}_data" / path).is_file():
                raise RuntimeError(f"多轮标注文件不存在: {key}")
        pair = {"id": s["id"], "query": s["query"], "history": s["history"], "expected_docs": s["expected_docs"]}
        for mode in ("before", "after"):
            t = time.perf_counter()
            rewrite = rewrite_query(s["query"], s["history"], llm) if mode == "after" else None
            q = rewrite["retrieval_query"] if rewrite else s["query"]
            top = vs.retrieve_top_k(q, k=10)
            pair[mode] = {**retrieval_metrics(top, s["expected_docs"]),
                          "elapsed_ms": (time.perf_counter() - t) * 1000, "rewrite": rewrite}
        history_rows.append(pair)
    dump(out / "history.json", {"rows": history_rows,
                                 "before": summarize([r["before"] for r in history_rows]),
                                 "after": summarize([r["after"] for r in history_rows])})
    print("History complete", flush=True)

    # 用生产 prepare_context/gate/judge/prompt/citation 清理，对同一重排池仅改变最终 M。
    from rag_qa.core import rag_pipeline
    from rag_qa.core.rag_pipeline import RAGSystem
    from rag_qa.core.prompts import RAGPrompts
    original_m = rag_pipeline.conf.CANDIDATE_M
    rerank_rows = []
    answer_ids = {"q002", "q030", "q008"}
    try:
        for s in samples:
            parents = vs._get_unique_parent_docs([vs._doc_from_hit(x) for x in baseline_top[s["id"]]])
            t = time.perf_counter()
            if len(parents) >= 2:
                scores = vs.reranker.predict([[s["query"], d.page_content] for d in parents])
                ranked = [d for _, d in sorted(zip(scores, parents), key=lambda x: x[0], reverse=True)]
            else:
                ranked = parents
            reranker_ms = (time.perf_counter() - t) * 1000
            pool = [{"source": d.metadata.get("source"), "file_path": d.metadata.get("file_path"),
                     "parent_id": d.metadata.get("parent_id"), "text_sha256": hashlib.sha256(d.page_content.encode()).hexdigest()}
                    for d in ranked]
            for m in (2, 3, 5):
                rag_pipeline.conf.CANDIDATE_M = m
                rag = RAGSystem.__new__(RAGSystem)
                rag.vector_store = SimpleNamespace(hybrid_search_with_rerank=lambda *a, **kw: ranked[:m],
                                                    max_relevance_score=vs.max_relevance_score)
                rag.rag_prompt, rag.llm = RAGPrompts.rag_prompt(), llm
                t = time.perf_counter()
                context, citations, docs = rag.prepare_context(s["query"], strategy="直接检索")
                prepare_ms = (time.perf_counter() - t) * 1000
                top = [{"source": d.metadata.get("source"), "file_path": d.metadata.get("file_path")} for d in docs]
                metric = retrieval_metrics(top, s["expected_docs"])
                keys = metric["keys"]
                row = {"id": s["id"], "m": m, **metric, "pool": pool,
                       "hit_at_k": bool(set(keys) & set(s["expected_docs"])),
                       "coverage_at_k": len(set(keys) & set(s["expected_docs"])) / len(set(s["expected_docs"])),
                       "selected_parents_before_file_dedup": min(m, len(ranked)), "injected_parents": len(docs),
                       "context_chars": len(context), "context_bge_tokens": len(vs.reranker.tokenizer.encode(context, add_special_tokens=False)),
                       "reranker_ms": reranker_ms, "prepare_ms": prepare_ms,
                       "parent_token_lengths": [len(vs.reranker.tokenizer.encode(d.page_content, add_special_tokens=False)) for d in docs],
                       "reranker_max_length": vs.reranker.max_length or vs.reranker.tokenizer.model_max_length,
                       "answer": None, "answer_correctness": None, "citation_semantic_accuracy": None}
                if s["id"] in answer_ids:
                    try:
                        call_start = len(api_calls)
                        t = time.perf_counter()
                        verdict = rag.assess_support(s["query"], context) if docs else None
                        if verdict and verdict["verdict"] == "insufficient":
                            context, citations = rag_pipeline._INSUFFICIENT_NOTE, []
                        elif verdict and verdict["verdict"] == "partial":
                            context = "证据仅部分充分，仅回答有依据部分并说明缺失。\n" + context
                        prompt = rag.rag_prompt.format(context=context, history="", question=s["query"])
                        raw = llm(prompt)
                        answer = rag._finalize_answer(raw, len(citations))
                        row.update(answer=answer, citations=citations, support_verdict=verdict,
                                   judge_generation_ms=(time.perf_counter() - t) * 1000,
                                   api_calls=api_calls[call_start:], answer_points=s["answer_points"],
                                   prompt_chars=len(prompt), prompt_bge_tokens=len(vs.reranker.tokenizer.encode(prompt, add_special_tokens=False)))
                        row["reconstructed_serial_ms"] = (row["judge_generation_ms"] + prepare_ms + reranker_ms
                                               + next(r["embedding_ms"] for r in routes if r["id"] == s["id"])
                                               + next(r["elapsed_ms"] for r in baseline_rows if r["id"] == s["id"]))
                    except Exception as exc:
                        row["generation_error"] = type(exc).__name__ + ": " + str(exc)[:250]
                rerank_rows.append(row)
            print(f"Rerank {s['id']} complete", flush=True)
    finally:
        rag_pipeline.conf.CANDIDATE_M = original_m
    dump(out / "reranker.json", {"rows": rerank_rows, "answer_subset": sorted(answer_ids),
                                 "tokenizer": "bge-reranker-large (context diagnostic, not Qwen billing)",
                                 "groups": {str(m): {"n": len(samples),
                                    **{key: statistics.mean(r[key] for r in rerank_rows if r["m"] == m)
                                       for key in ("recall5", "mrr10", "hit_at_k", "coverage_at_k", "context_chars",
                                                   "context_bge_tokens", "reranker_ms", "injected_parents")}}
                                            for m in (2, 3, 5)}})
    print("Reranker complete", flush=True)

    if skip_chunks:
        dump(out / "completion.json", {"stats_after": client.get_collection_stats(cfg.MILVUS_COLLECTION_NAME),
                                       "api_calls": api_calls, "chunks": "skipped by argument",
                                       "config_sha256_after": hashlib.sha256((ROOT / "config.ini").read_bytes()).hexdigest()})
        return

    if snapshot is None:
        raise ValueError("Chunk 实验需要 --snapshot 指定事先分析的数据")
    analysis = json.loads((snapshot / "analysis.json").read_text(encoding="utf-8"))
    if analysis["eval_sha256"] != hashlib.sha256((ROOT / "eval/devdocs_eval_set_v1.jsonl").read_bytes()).hexdigest():
        raise ValueError("评测集在分析后发生变化")
    raw_docs = json.loads((snapshot / "documents.json").read_text(encoding="utf-8"))
    docs = [Document(**d) for d in raw_docs]
    # 先分析段落分布再取 p75/p95，固定父块和 overlap，只改变子块大小。
    p = analysis["paragraph_lengths"]
    short = round(p["p75"] / 50) * 50
    long = round(p["p95"] / 50) * 50
    if not 50 < short < 300 < long <= 1200:
        raise ValueError("段落分位数未给出基线两侧可用候选，需重新分析，禁止自动凑参数")
    groups = []
    prefix = "devdocs_exp_" + uuid.uuid4().hex[:12]
    for child in (300, short, long):
        chunks = split_documents(docs, 1200, child, 50)
        store = copy.copy(vs)
        store.collection_name = f"{prefix}_c{child}"
        if not store.collection_name.startswith("devdocs_exp_") or client.has_collection(store.collection_name):
            raise RuntimeError("实验必须使用全新独立 Collection")
        store._create_or_load_collection()
        dump(out / f"chunk_{child}_collection.json", {"collection": store.collection_name,
             "parent": 1200, "child": child, "overlap": 50, "children": len(chunks)})
        t = time.perf_counter()
        for start in range(0, len(chunks), 64):
            store.add_documents(chunks[start:start + 64])
            if start % 2048 == 0:
                print(f"Chunk {child}: {start}/{len(chunks)} indexed", flush=True)
        client.flush(store.collection_name)
        client.load_collection(store.collection_name)
        build_ms = (time.perf_counter() - t) * 1000
        store.retrieve_top_k("Milvus HNSW", k=10)
        rows = []
        for s in samples:
            runs = []
            for _ in range(3):
                t = time.perf_counter()
                top = store.retrieve_top_k(s["query"], k=10, query_embeddings=embeddings[s["id"]])
                runs.append((time.perf_counter() - t) * 1000)
            rows.append({"id": s["id"], **retrieval_metrics(top, s["expected_docs"]),
                         "elapsed_ms": statistics.median(runs), "search_ms_runs": runs,
                         "recovered_parents": len(store._get_unique_parent_docs([store._doc_from_hit(x) for x in top]))})
        group = {"parent": 1200, "child": child, "overlap": 50, "collection": store.collection_name,
                 "children": len(chunks), "parents": len({c.metadata['parent_id'] for c in chunks}),
                 "unique_child_text_ids": len({hashlib.md5(c.page_content.encode()).hexdigest() for c in chunks}),
                 "stats": client.get_collection_stats(store.collection_name), "build_ms": build_ms,
                 "children_over_limit": sum(len(c.page_content) > child for c in chunks),
                 "child_lengths": distribution([len(c.page_content) for c in chunks]),
                 "summary": summarize(rows), "rows": rows}
        dump(out / f"chunk_{child}.json", group)
        groups.append(group)
        # 释放本次加载的实验集合，保留数据和结果；不 drop，也不释放生产集合。
        client.release_collection(store.collection_name)
    dump(out / "chunks.json", {"selection": {"paragraph_p75": p["p75"], "paragraph_p95": p["p95"],
                                              "short": short, "long": long}, "groups": groups})
    dump(out / "completion.json", {"stats_after": client.get_collection_stats(cfg.MILVUS_COLLECTION_NAME),
                                   "api_calls": api_calls,
                                   "config_sha256_after": hashlib.sha256((ROOT / "config.ini").read_bytes()).hexdigest()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("analyze", "live"), default="analyze")
    parser.add_argument("--snapshot", type=Path, help="已分析的 documents.json 所在目录")
    parser.add_argument("--skip-chunks", action="store_true", help="API 恢复后仅补跑融合/历史/重排，避免重复建库")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "eval/results" / ("four_optimization_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    out.mkdir(parents=True, exist_ok=False)
    print(f"OUTPUT={out}", flush=True)
    if args.mode == "analyze":
        analyze(out)
    else:
        try:
            run_live(out, args.snapshot, args.skip_chunks)
        except Exception as exc:
            dump(out / "failure.json", {"error_type": type(exc).__name__, "reason": str(exc)[:500],
                                       "completed_artifacts": sorted(p.name for p in out.iterdir())})
            raise


if __name__ == "__main__":
    main()
