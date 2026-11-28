"""基线评测的数据校验与指标；不导入 RAG，不写知识库。"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics


CATEGORIES = {"基础概念": 20, "精确技术参数": 20, "配置与使用": 15, "技术对比": 15,
              "复杂问题": 10, "多轮追问": 10, "错误排查": 5, "无答案问题": 5}


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_catalog(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {row["id"]: row for row in map(json.loads, stream)}


def parent_key(row):
    text = row.get("parent_content", row.get("page_content", ""))
    return (row["source"], row["file_path"], row["parent_id"], hashlib.sha256(text.encode()).hexdigest())


def annotation_parent_key(row):
    return (row["source"], row["file_path"], row["parent_id"], row["parent_sha256"])


def ranked_metrics(ranking, relevant, recall_k=5, ranking_k=10):
    """严格集合召回；重复相关 ID 只记一次，MRR/NDCG 保留实际排名位置。"""
    relevant = set(relevant)
    if not relevant:
        return {f"recall_at_{recall_k}": None, f"hit_at_{recall_k}": None,
                f"mrr_at_{ranking_k}": None, f"ndcg_at_{ranking_k}": None}
    seen, gains = set(), []
    for item in ranking[:ranking_k]:
        gains.append(int(item in relevant and item not in seen))
        seen.add(item)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(ranking_k, len(relevant))))
    first = next((i + 1 for i, g in enumerate(gains) if g), None)
    return {f"recall_at_{recall_k}": len(set(ranking[:recall_k]) & relevant) / len(relevant),
            f"hit_at_{recall_k}": float(bool(set(ranking[:recall_k]) & relevant)),
            f"mrr_at_{ranking_k}": 1 / first if first else 0.0, f"ndcg_at_{ranking_k}": dcg / ideal}


def latency_stats(values):
    if not values:
        return {"n": 0, "mean_ms": None, "p95_ms": None}
    ordered = sorted(values)
    return {"n": len(values), "mean_ms": statistics.mean(values),
            "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def validate_dataset(samples, catalog):
    ids, questions = set(), set()
    for sample in samples:
        assert sample["id"] not in ids and sample["question"].strip() not in questions
        ids.add(sample["id"])
        questions.add(sample["question"].strip())
        assert sample["category"] in CATEGORIES and sample["split"] in {"dev", "test"}
        assert type(sample["answerable"]) is bool and isinstance(sample["history"], list)
        assert sample["expected_answer"].strip() and sample["answer_points"]
        if sample["category"] == "多轮追问":
            assert sample["history"] and all(h["question"] and h["answer"] for h in sample["history"])
        if not sample["answerable"]:
            assert not sample["relevant_chunk_ids"] and not sample["relevant_doc_ids"]
            assert sample["absence_checks"]
            for marker in sample["absence_checks"]:
                assert not any(marker.lower() in row["parent_content"].lower() for row in catalog.values())
            continue
        assert sample["relevant_chunk_ids"] and sample["relevant_doc_ids"] and sample["evidence"]
        expected_parents = {annotation_parent_key(p) for p in sample["relevant_documents"]}
        assert set(sample["relevant_doc_ids"]) == {p[2] for p in expected_parents}
        for key in sample["relevant_chunk_ids"]:
            assert key in catalog and parent_key(catalog[key]) in expected_parents
        for evidence in sample["evidence"]:
            row = catalog[evidence["chunk_id"]]
            assert evidence["quote"] in row["text"]
            assert evidence["parent_quote"] in row["parent_content"]
            assert evidence["annotation_anchor"].casefold() in row["parent_content"].casefold()
            assert evidence["source"] == row["source"] and evidence["file_path"] == row["file_path"]
    return True
