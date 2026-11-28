"""真实模型/Milvus/WebSocket 缓存冒烟；独立 MySQL 库与 Redis 前缀，至多一次 RAG 生成。"""
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
import uuid

import pymysql

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    # 沿用当前 config.ini；只在验证进程内排除遗留环境 Key 覆盖。
    old_key = os.environ.pop("DASHSCOPE_API_KEY", None)
    from base.config import Config
    from storage.db.mysql_client import MySQLClient
    from base.logger import logger
    cfg = Config()
    secrets = [key for key in (old_key, cfg.DASHSCOPE_API_KEY) if key]

    def redact(value):
        text = str(value)
        for key in secrets:
            text = text.replace(key, "[REDACTED]")
        return text

    class SecretFilter(logging.Filter):
        def filter(self, record):
            record.msg, record.args = redact(record.getMessage()), ()
            return True

    for handler in logger.handlers:
        handler.addFilter(SecretFilter())
    run = uuid.uuid4().hex[:12]
    test_db = "devdocs_cache_live_" + run
    namespace = "devdocsrag:test:live:" + run
    production_db = cfg.MYSQL_DATABASE
    config_sha = hashlib.sha256((ROOT / "config.ini").read_bytes()).hexdigest()
    result = {"model": cfg.LLM_MODEL, "base_url": cfg.DASHSCOPE_BASE_URL,
              "database": test_db, "redis_namespace": namespace, "api_calls": [], "requests": []}
    out = ROOT / "eval/results" / ("redis_cache_live_" + run + ".json")
    admin = pymysql.connect(host=cfg.MYSQL_HOST, user=cfg.MYSQL_USER,
                            password=cfg.MYSQL_PASSWORD, database=production_db)
    qa = None

    def snapshot():
        admin.commit()
        with admin.cursor() as cur:
            cur.execute("SELECT id,session_id,question,answer,timestamp FROM conversations ORDER BY id")
            rows = cur.fetchall()
        return {"rows": len(rows), "sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, default=str).encode()).hexdigest()}

    def instrument(client, stage):
        original = client.chat.completions.create
        def create(**kwargs):
            if len(result["api_calls"]) >= 8:
                raise RuntimeError("cache smoke API call budget reached")
            result["api_calls"].append({"stage": stage, "model": kwargs["model"],
                                         "stream": bool(kwargs.get("stream"))})
            return original(**kwargs)
        client.chat.completions.create = create

    result["production_before"] = snapshot()
    try:
        assert test_db != production_db and test_db.startswith("devdocs_cache_live_")
        with admin.cursor() as cur:
            cur.execute(f"CREATE DATABASE `{test_db}` CHARACTER SET utf8mb4")
            cur.execute(f"CREATE TABLE `{test_db}`.conversations LIKE `{production_db}`.conversations")
        os.environ["MYSQL_DATABASE"] = test_db
        os.environ["REDIS_CACHE_NAMESPACE"] = namespace
        os.environ["REDIS_CACHE_TTL"] = "120"
        import app
        from fastapi.testclient import TestClient
        qa = app.qa_system
        assert qa.mysql_client.config.MYSQL_DATABASE == test_db
        assert qa.answer_cache.namespace == namespace
        instrument(qa.client, "main")
        instrument(qa.rag_system.strategy_selector.client, "strategy")
        vs = qa.vector_store
        result["collection"] = vs.collection_name
        result["collection_before"] = vs.client.get_collection_stats(vs.collection_name)
        search = vs.hybrid_search_with_rerank
        searches = []
        def traced_search(question, *args, **kwargs):
            searches.append({"query": question, "k": kwargs.get("k"), "source_filter": kwargs.get("source_filter")})
            return search(question, *args, **kwargs)
        vs.hybrid_search_with_rerank = traced_search
        question = "Transformers tokenizer 支持哪些子词分词算法？请用一句话回答并引用来源。"
        sid = str(uuid.uuid4())
        with TestClient(app.app) as client:
            for index in range(2):
                start = time.perf_counter()
                before_calls, before_searches = len(result["api_calls"]), len(searches)
                frames = []
                with client.websocket_connect("/api/stream") as ws:
                    ws.send_json({"query": question, "session_id": sid})
                    while True:
                        frame = ws.receive_json()
                        frames.append(frame)
                        if frame["type"] in {"end", "error"}:
                            break
                answer = "".join(f["token"] for f in frames if f["type"] == "token")
                row = {"request": index + 1, "answer": answer,
                       "frame_types": [f["type"] for f in frames], "end": frames[-1],
                       "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
                       "api_calls": len(result["api_calls"]) - before_calls,
                       "searches": len(searches) - before_searches,
                       "cached": qa.answer_cache.get(qa.answer_cache.make_key(question)) is not None}
                result["requests"].append(row)
                print(f"request={index+1} api_calls={row['api_calls']} searches={row['searches']} cached={row['cached']}", flush=True)
                assert frames[0]["type"] == "start" and frames[-1]["type"] == "end"
                assert answer and frames[-1].get("citations")
                if index == 0:
                    result["support_verdict"] = qa.rag_system.last_support_verdict
                    result["generation_complete"] = qa._last_llm_complete
                    assert row["cached"], "真实 RAG 结果未满足缓存准入，停止避免重复模型调用"
                else:
                    assert row["api_calls"] == 0 and row["searches"] == 0
                    assert answer == result["requests"][0]["answer"]
                    assert row["end"]["citations"] == result["requests"][0]["end"]["citations"]
            history = client.get("/api/history/" + sid).json()["history"]
            assert len(history) == 2 and all(h["answer"] == answer for h in history)
            result["saved_mysql_rounds"] = len(history)
        result["search_trace"] = searches
        result["collection_after"] = vs.client.get_collection_stats(vs.collection_name)
        assert result["collection_before"] == result["collection_after"]
        result["passed"] = True
    except Exception as exc:
        result.update(passed=False, error_type=type(exc).__name__, error=redact(exc))
    finally:
        if qa:
            assert qa.answer_cache.namespace == namespace
            keys = list(qa.answer_cache.client.scan_iter(match=namespace + ":*"))
            if keys:
                qa.answer_cache.client.delete(*keys)
            qa.mysql_client.close()
        assert test_db != production_db and test_db.startswith("devdocs_cache_live_")
        with admin.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS `{test_db}`")
        result["production_after"] = snapshot()
        result["production_preserved"] = result["production_before"] == result["production_after"]
        result["config_ini_unchanged"] = config_sha == hashlib.sha256((ROOT / "config.ini").read_bytes()).hexdigest()
        result["isolated_data_removed"] = True
        admin.close()
        out.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(result, ensure_ascii=False, indent=2)
        assert all(key not in serialized for key in secrets)
        out.write_text(serialized, encoding="utf-8")
        print("Evidence:", out, "passed=", result.get("passed"), flush=True)
    return result.get("passed") and result["production_preserved"] and result["config_ini_unchanged"]


if __name__ == "__main__":
    sys.exit(not main())
