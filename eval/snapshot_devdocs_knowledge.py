"""导出当前 Milvus 可寻址子块的只读快照；不加载模型、不创建或更新 Collection。"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from base.config import Config
from pymilvus import MilvusClient


def export(out):
    out.mkdir(parents=True, exist_ok=False)
    cfg = Config()
    client = MilvusClient(uri=f"http://{cfg.MILVUS_HOST}:{cfg.MILVUS_PORT}", db_name=cfg.MILVUS_DATABASE_NAME)
    if not client.has_collection(cfg.MILVUS_COLLECTION_NAME):
        raise RuntimeError("Collection missing; creation is forbidden")
    fields = ["id", "text", "parent_id", "parent_content", "source", "file_path", "repo", "version", "doc_type"]
    rows, buckets = {}, {}
    # 当前主键为 MD5；分 16 个前缀读取，避免 query 的单次窗口限制。
    for prefix in "0123456789abcdef":
        batch = client.query(cfg.MILVUS_COLLECTION_NAME, filter=f'id like "{prefix}%"',
                             output_fields=fields, limit=16384, consistency_level="Strong")
        if len(batch) == 16384:
            raise RuntimeError("Prefix bucket reached query window; use a finer prefix before accepting snapshot")
        buckets[prefix] = len(batch)
        for row in batch:
            if hashlib.md5(row["text"].encode()).hexdigest() != row["id"]:
                raise RuntimeError("Current PK scheme changed; do not silently assign new labels")
            rows[row["id"]] = row
    parents = defaultdict(set)
    for row in rows.values():
        parents[row["parent_id"]].add((row["source"], row["file_path"], hashlib.sha256(row["parent_content"].encode()).hexdigest()))
    with gzip.open(out / "milvus_catalog.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in sorted(rows.values(), key=lambda r: r["id"]):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {"collection": cfg.MILVUS_COLLECTION_NAME, "database": cfg.MILVUS_DATABASE_NAME,
            "stats": client.get_collection_stats(cfg.MILVUS_COLLECTION_NAME), "rows": len(rows),
            "buckets": buckets, "sources": dict(Counter(r["source"] for r in rows.values())),
            "unique_source_files": len({(r["source"], r["file_path"]) for r in rows.values()}),
            "unique_parents": len(parents), "parent_id_collisions": sum(len(v)>1 for v in parents.values()),
            "unique_parent_provenance": sum(len(v) for v in parents.values()),
            "schema": client.describe_collection(cfg.MILVUS_COLLECTION_NAME),
            "indexes": {name: client.describe_index(cfg.MILVUS_COLLECTION_NAME, index_name=name)
                        for name in client.list_indexes(cfg.MILVUS_COLLECTION_NAME)}}
    (out / "environment.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k:v for k,v in meta.items() if k not in {"schema", "indexes"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    export(parser.parse_args().out_dir)
