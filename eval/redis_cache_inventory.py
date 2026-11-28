"""只读 SCAN 盘点正式问答缓存；--migrate 显式迁移已确认有效的旧 1 小时缓存。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import redis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from base.config import Config
from storage.db.mysql_client import MySQLClient  # 保持项目现有 logger 导入顺序
from storage.cache.redis_cache import RedisAnswerCache, valid_payload


def inventory(cache):
    client = cache.client
    seconds, micros = client.time()
    records = []
    for key in sorted(set(cache.answer_keys())):
        row = {"key": key}
        try:
            pipeline = client.pipeline(transaction=False)
            pipeline.type(key)
            pipeline.pttl(key)
            pipeline.get(key)
            kind, remaining, raw = pipeline.execute(raise_on_error=False)
            row["pttl_ms"] = remaining
            if kind == "none" or remaining == -2:
                row["status"] = "expired_during_scan"
            elif kind != "string":
                row["status"] = "invalid_type"
            else:
                row["value_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
                try:
                    payload = json.loads(raw)
                    created = payload.get("created_at") if isinstance(payload, dict) else None
                    time_known = type(created) is int and 0 < created <= seconds
                    logically_expired = time_known and created + cache.ttl <= seconds
                    row.update(payload_valid=valid_payload(payload),
                               current=cache.current_payload(key, payload) and time_known and not logically_expired,
                               kb_version_current=isinstance(payload, dict) and payload.get("kb_version") == cache.kb_version,
                               created_at=created, logically_expired=logically_expired,
                               write_time_confirmed=time_known)
                    row["status"] = "current" if row["current"] else "invalid_or_unrecognized"
                except (ValueError, TypeError, OverflowError):
                    row["status"] = "invalid_json"
        except redis.RedisError as exc:
            row.update(status="read_error", error_type=type(exc).__name__)
        records.append(row)
    buckets = {"no_ttl": 0, "expired_during_scan": 0, "<=60s": 0, "60s..1h": 0,
               "1h..1d": 0, "1d..7d": 0, ">7d": 0}
    for row in records:
        ttl = row.get("pttl_ms", -2)
        bucket = ("no_ttl" if ttl == -1 else "expired_during_scan" if ttl == -2 else
                  "<=60s" if ttl <= 60000 else "60s..1h" if ttl <= 3600000 else
                  "1h..1d" if ttl <= 86400000 else "1d..7d" if ttl <= 604800000 else ">7d")
        buckets[bucket] += 1
    keyspace = client.info("keyspace")
    return {"timestamp_utc": datetime.fromtimestamp(seconds + micros / 1e6, timezone.utc).isoformat(),
            "namespace": cache.namespace, "configured_ttl": cache.ttl,
            "qa_live_records": sum(r.get("pttl_ms", -2) != -2 for r in records),
            "effective_current_records": sum(r.get("current", False) for r in records),
            "no_ttl_records": sum(r.get("pttl_ms") == -1 for r in records),
            "invalid_or_unrecognized_records": sum(r["status"] not in {"current", "expired_during_scan"} for r in records),
            "old_kb_version_records": sum(r.get("kb_version_current") is False for r in records),
            "logically_expired_records": sum(r.get("logically_expired", False) for r in records),
            "ttl_distribution": buckets, "records": records,
            "fifo_index": cache.index_key, "fifo_index_pttl_ms": client.pttl(cache.index_key),
            "current_db_total_keys": client.dbsize(),
            "instance_total_keys": sum(db["keys"] for db in keyspace.values()), "keyspace": keyspace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migrate", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cache = RedisAnswerCache(Config())
    result = {"before": inventory(cache)}
    if args.migrate:
        result["migration"] = cache.migrate_existing(previous_ttl=3600)
        result["after"] = inventory(cache)
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
