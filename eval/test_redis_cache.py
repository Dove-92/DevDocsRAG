"""缓存验收：真实 Redis/MySQL 隔离数据 + 确定性 RAG 桩；不消耗模型 API。"""
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import pymysql
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from base.config import Config
from storage.db.mysql_client import MySQLClient
from base.logger import logger
from storage.cache.redis_cache import RedisAnswerCache, is_independent, normalize_question
from qa_system import IntegratedQASystem

QUESTION = "Transformers 的 tokenizer 有什么作用？"
CITATIONS = [{"source": "transformers", "file_path": "test/tokenizer.md", "repo": "huggingface/transformers",
              "version": "test", "doc_type": "guide", "url": "https://github.com/huggingface/transformers"}]
ANSWER = "Tokenizer 将文本编码为模型输入。[来源1]"
EVIDENCE = {}


def fingerprint(connection):
    connection.commit()
    with connection.cursor() as cur:
        cur.execute("SELECT id,session_id,question,answer,timestamp FROM conversations ORDER BY id")
        rows = cur.fetchall()
    return {"rows": len(rows), "sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, default=str).encode()).hexdigest()}


class StubRAG:
    def __init__(self, qa):
        self.qa, self.calls = qa, []
        self.complete = True
        self.verdict = {"verdict": "sufficient", "reason": "explicit evidence"}
        self.answer, self.citations = ANSWER, copy.deepcopy(CITATIONS)

    def generate_answer(self, question, source_filter=None, history=None):
        self.calls.append((question, source_filter, history))
        self.last_citations = copy.deepcopy(self.citations)
        self.last_context_docs = [SimpleNamespace(metadata=CITATIONS[0])]
        self.last_support_verdict = self.verdict
        answer, complete = self.answer, self.complete
        def stream():
            status = {"complete": False}
            self.qa._last_llm_status = status
            yield answer[:8]
            yield answer[8:]
            status["complete"] = complete
            self.qa._last_llm_complete = complete
        return stream()


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = Config()
        cls.production_db = cfg.MYSQL_DATABASE
        cls.admin = pymysql.connect(host=cfg.MYSQL_HOST, user=cfg.MYSQL_USER,
                                    password=cfg.MYSQL_PASSWORD, database=cfg.MYSQL_DATABASE)
        cls.before = fingerprint(cls.admin)
        cls.test_db = "devdocs_cache_test_" + uuid.uuid4().hex[:12]
        assert cls.test_db != cls.production_db and cls.test_db.startswith("devdocs_cache_test_")
        cls.storage = None
        try:
            with cls.admin.cursor() as cur:
                cur.execute(f"CREATE DATABASE `{cls.test_db}` CHARACTER SET utf8mb4")
                cur.execute(f"CREATE TABLE `{cls.test_db}`.conversations LIKE `{cls.production_db}`.conversations")
            cfg.MYSQL_DATABASE = cls.test_db
            cfg.REDIS_CACHE_NAMESPACE = "devdocsrag:test:cache:" + uuid.uuid4().hex
            cls.cfg = cfg
            cls.storage = MySQLClient(cfg)
            cls.cache = RedisAnswerCache(cfg)
            assert cls.cache.client.ping(), "真实 Redis 必须可用，不能以桩代替"
        except Exception:
            # setUpClass 失败时 unittest 不执行 tearDownClass，也必须清理隔离库。
            if cls.storage:
                cls.storage.close()
            with cls.admin.cursor() as cur:
                cur.execute(f"DROP DATABASE IF EXISTS `{cls.test_db}`")
            cls.admin.close()
            raise
        EVIDENCE.update(test_database=cls.test_db, namespace=cfg.REDIS_CACHE_NAMESPACE, production_before=cls.before)

    @classmethod
    def tearDownClass(cls):
        keys = list(cls.cache.client.scan_iter(match=cls.cfg.REDIS_CACHE_NAMESPACE + ":*"))
        if keys:
            cls.cache.client.delete(*keys)
        cls.storage.close()
        assert cls.test_db != cls.production_db and cls.test_db.startswith("devdocs_cache_test_")
        with cls.admin.cursor() as cur:
            cur.execute(f"DROP DATABASE `{cls.test_db}`")
        after = fingerprint(cls.admin)
        cls.admin.close()
        EVIDENCE.update(production_after=after, isolated_data_removed=True)
        assert cls.before == after, "正式历史必须完整保留"

    def setUp(self):
        self.cache.ttl = 604800
        for key in self.cache.client.scan_iter(match=self.cfg.REDIS_CACHE_NAMESPACE + ":*"):
            self.cache.client.delete(key)
        self.qa = IntegratedQASystem.__new__(IntegratedQASystem)
        self.qa.config, self.qa.logger = self.cfg, logger
        self.qa.mysql_client, self.qa.answer_cache = self.storage, self.cache
        self.qa.rag_system = StubRAG(self.qa)
        self.qa.last_citations = []
        self.sid = str(uuid.uuid4())

    def ask(self, question=QUESTION, source_filter=None, sid=None):
        frames = list(self.qa.query(question, source_filter, sid or self.sid))
        self.assertEqual(("", True), frames[-1])
        return "".join(token for token, _ in frames)

    def test_miss_then_hit_and_mysql_recent_five(self):
        key = self.cache.make_key(QUESTION)
        self.assertIsNone(self.cache.get(key))
        self.assertEqual(ANSWER, self.ask())
        self.assertGreater(self.cache.client.ttl(key), 0)
        for _ in range(6):
            self.assertEqual(ANSWER, self.ask())
        self.assertEqual(1, len(self.qa.rag_system.calls))
        self.assertEqual(CITATIONS, self.qa.last_citations)
        with self.storage.connection.cursor() as cur:
            cur.execute("SELECT question,answer FROM conversations WHERE session_id=%s", (self.sid,))
            self.assertEqual(7, len(cur.fetchall()))
        self.assertEqual(5, len(self.qa.get_session_history(self.sid)))

    def test_different_question_filter_and_session(self):
        self.ask()
        self.ask("Milvus 如何创建 Collection？")
        self.ask(source_filter="milvus")
        self.assertEqual(3, len(self.qa.rag_system.calls))
        self.assertEqual(ANSWER, self.ask(sid=str(uuid.uuid4())))
        self.assertEqual(3, len(self.qa.rag_system.calls))

    def test_keys_isolate_kb_model_and_retrieval_conditions(self):
        original = self.cache.make_key(QUESTION)
        for attr, value in (("REDIS_CACHE_KB_VERSION", "2"), ("CANDIDATE_M", 3),
                            ("RETRIEVAL_K", 20), ("LLM_MODEL", "other"),
                            ("MILVUS_COLLECTION_NAME", "other"), ("SUPPORT_JUDGE", False)):
            cfg = copy.copy(self.cfg)
            setattr(cfg, attr, value)
            self.assertNotEqual(original, RedisAnswerCache(cfg).make_key(QUESTION))
        self.assertEqual(original, self.cache.make_key("  " + QUESTION + "\n", ""))
        self.assertNotEqual(self.cache.make_key('Transformers encode("a  b")'),
                            self.cache.make_key('Transformers encode("a b")'))
        self.assertEqual("é", normalize_question(" e\u0301\r\n"))

    def test_followups_bypass_even_if_entry_exists(self):
        self.ask()
        for question in ("它的参数有什么作用？", "那它会影响内存吗？", "M 参数有什么作用？", "为什么？"):
            key = self.cache.make_key(question)
            self.cache.client.set(key, json.dumps({"schema": 1, "answer": "错误缓存[来源1]", "citations": CITATIONS}), ex=60)
            before = len(self.qa.rag_system.calls)
            self.assertEqual(ANSWER, self.ask(question))
            self.assertEqual(before + 1, len(self.qa.rag_system.calls))
        self.assertFalse(is_independent("它是什么？", []))
        self.assertFalse(is_independent("tokenizer 怎么配置？", [{"question": "q", "answer": "a"}]))
        self.assertTrue(is_independent(QUESTION, [{"question": "Milvus HNSW", "answer": "a"}]))

    def test_expiry_runs_rag_again(self):
        self.cache.ttl = 1
        self.ask()
        time.sleep(1.2)
        self.ask()
        self.assertEqual(2, len(self.qa.rag_system.calls))

    def test_unavailable_redis_falls_back(self):
        cfg = copy.copy(self.cfg)
        cfg.REDIS_HOST, cfg.REDIS_PORT = "127.0.0.1", 1
        self.qa.answer_cache = RedisAnswerCache(cfg)
        self.ask()
        self.ask()
        self.assertEqual(2, len(self.qa.rag_system.calls))
        self.assertEqual(2, len(self.qa.get_session_history(self.sid)))

    def test_corrupt_json_or_payload_falls_back(self):
        key = self.cache.make_key(QUESTION)
        for raw in ("broken json", "[]", json.dumps({"schema": 9}),
                    json.dumps({"schema": 1, "answer": "bad[来源9]", "citations": CITATIONS})):
            self.cache.client.set(key, raw, ex=60)
            self.ask()
        self.assertEqual(4, len(self.qa.rag_system.calls))

    def test_rejects_incomplete_weak_or_invalid_citations(self):
        key = self.cache.make_key(QUESTION)
        for verdict in (None, {"verdict": "partial"}, {"verdict": "insufficient"},
                        {"verdict": "sufficient", "reason": "parse_failed"},
                        {"verdict": "sufficient", "reason": "keyword_fallback"},
                        {"verdict": "sufficient", "reason": "judge_error:timeout"},
                        {"verdict": "sufficient", "reason": "disabled"}):
            self.qa.rag_system.verdict = verdict
            self.ask()
            self.assertIsNone(self.cache.client.get(key))
        self.qa.rag_system.verdict = {"verdict": "sufficient"}
        self.qa.rag_system.complete = False
        self.ask()
        self.assertIsNone(self.cache.client.get(key))
        self.qa.rag_system.complete = True
        for answer in ("", "没有引用", "错误引用[来源2]"):
            self.qa.rag_system.answer = answer
            self.ask()
            self.assertIsNone(self.cache.client.get(key))
        self.qa.rag_system.answer = ANSWER
        self.qa.rag_system.citations[0]["file_path"] = "not-retrieved.md"
        self.ask()
        self.assertIsNone(self.cache.client.get(key))

    def test_client_disconnect_does_not_cache_partial(self):
        stream = self.qa.query(QUESTION, session_id=self.sid)
        next(stream)
        stream.close()
        self.assertIsNone(self.cache.client.get(self.cache.make_key(QUESTION)))
        self.assertEqual([], self.qa.get_session_history(self.sid))

    def test_interleaved_streams_keep_their_own_evidence(self):
        first = self.qa.query(QUESTION, session_id=self.sid)
        next(first)
        self.qa.rag_system.answer = "证据不全[来源1]"
        self.qa.rag_system.verdict = {"verdict": "partial"}
        second_question = "Milvus 如何创建 Collection？"
        second = self.qa.query(second_question, session_id=str(uuid.uuid4()))
        next(second)
        list(first)
        self.assertEqual(ANSWER, self.cache.get(self.cache.make_key(QUESTION))["answer"])
        list(second)
        self.assertIsNone(self.cache.get(self.cache.make_key(second_question)))

    def test_write_error_and_disabled_fall_back(self):
        with patch.object(self.cache, "_fifo_script", side_effect=__import__("redis").ConnectionError()):
            self.assertEqual(ANSWER, self.ask())
        self.assertIsNone(self.cache.client.get(self.cache.make_key(QUESTION)))
        self.cache.ttl = 0
        self.ask()
        self.ask()
        self.assertEqual(3, len(self.qa.rag_system.calls))

    def test_websocket_protocol_and_source_display_data(self):
        with patch("qa_system.IntegratedQASystem", return_value=self.qa):
            module = importlib.import_module("app")
        with patch.object(module, "qa_system", self.qa), TestClient(module.app) as client:
            answers = []
            for _ in range(2):
                frames = []
                with client.websocket_connect("/api/stream") as ws:
                    ws.send_json({"query": QUESTION, "session_id": self.sid})
                    while True:
                        frame = ws.receive_json()
                        frames.append(frame)
                        if frame["type"] in {"end", "error"}:
                            break
                self.assertEqual("start", frames[0]["type"])
                self.assertEqual("end", frames[-1]["type"])
                self.assertTrue(frames[-1]["is_complete"])
                self.assertEqual(CITATIONS, frames[-1]["citations"])
                answers.append("".join(f["token"] for f in frames if f["type"] == "token"))
            self.assertEqual([ANSWER, ANSWER], answers)
            self.assertEqual(1, len(self.qa.rag_system.calls))
            history = client.get("/api/history/" + self.sid).json()["history"]
            self.assertEqual(2, len(history))

    def test_finish_reason_is_required(self):
        def chunk(content=None, finish=None):
            return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)])
        self.qa.client = SimpleNamespace(chat=SimpleNamespace(completions=Mock()))
        for finish in ("stop", "length", None, "content_filter"):
            self.qa.client.chat.completions.create.return_value = iter([chunk(ANSWER), chunk(finish=finish)])
            self.assertEqual(ANSWER, "".join(self.qa.call_dashscope("test")))
            self.assertEqual(finish == "stop", self.qa._last_llm_complete)
        def failed():
            yield chunk(ANSWER)
            raise TimeoutError("isolated test")
        self.qa.client.chat.completions.create.return_value = failed()
        self.assertEqual(ANSWER, "".join(self.qa.call_dashscope("test")))
        self.assertFalse(self.qa._last_llm_complete)

    def put(self, question):
        key = self.cache.make_key(question)
        self.assertTrue(self.cache.store(key, ANSWER, copy.deepcopy(CITATIONS), complete=True,
                                        verdict={"verdict": "sufficient"},
                                        docs=[SimpleNamespace(metadata=CITATIONS[0])]))
        return key

    def test_policy_seven_days_and_reads_do_not_refresh(self):
        self.assertEqual(604800, Config().REDIS_CACHE_TTL)
        key = self.put(QUESTION)
        before = self.cache.client.pttl(key)
        score = self.cache.client.zscore(self.cache.index_key, key)
        self.assertTrue(604799000 <= before <= 604800000)
        time.sleep(0.03)
        self.assertEqual(ANSWER, self.cache.get(key)["answer"])
        after = self.cache.client.pttl(key)
        self.assertLess(after, before)
        self.assertEqual(score, self.cache.client.zscore(self.cache.index_key, key))
        # TTL 不参与原有问题/检索条件 Hash。
        cfg = copy.copy(self.cfg)
        cfg.REDIS_CACHE_TTL = 3600
        self.assertEqual(key, RedisAnswerCache(cfg).make_key(QUESTION))

    def test_policy_fifty_then_fifo_even_after_recent_read(self):
        keys = [self.put(f"Transformers policy {i}") for i in range(50)]
        self.assertEqual(set(keys), set(self.cache.answer_keys()))
        before = self.cache.client.pttl(keys[0])
        self.cache.get(keys[0])
        self.assertLessEqual(self.cache.client.pttl(keys[0]), before)
        latest = self.put("Transformers policy 50")
        self.assertIsNone(self.cache.get(keys[0]))
        self.assertEqual(set(keys[1:] + [latest]), set(self.cache.answer_keys()))
        self.assertEqual(50, self.cache.client.zcard(self.cache.index_key))

    def test_policy_rewrite_same_key_joins_fifo_tail(self):
        keys = [self.put(f"Milvus overwrite {i}") for i in range(50)]
        old_score = self.cache.client.zscore(self.cache.index_key, keys[0])
        self.put("Milvus overwrite 0")
        self.assertGreater(self.cache.client.zscore(self.cache.index_key, keys[0]), old_score)
        self.assertEqual(keys[0], self.cache.client.zrange(self.cache.index_key, -1, -1)[0])
        latest = self.put("Milvus overwrite 50")
        self.assertIsNone(self.cache.get(keys[1]))
        self.assertEqual(set([keys[0]] + keys[2:] + [latest]), set(self.cache.answer_keys()))

    def test_policy_expiry_not_counted_and_index_lives_long_enough(self):
        self.cache.ttl = 1
        expired = self.put("Milvus expires first")
        self.cache.ttl = 604800
        live = [self.put(f"Milvus long {i}") for i in range(49)]
        self.assertGreater(self.cache.client.pttl(self.cache.index_key), 604798000)
        time.sleep(1.2)
        self.assertIsNone(self.cache.get(expired))
        last = self.put("Milvus long last")
        self.assertEqual(set(live + [last]), set(self.cache.answer_keys()))
        self.assertIsNone(self.cache.client.zscore(self.cache.index_key, expired))

    def test_policy_concurrent_writes_stay_at_fifty(self):
        def write(index):
            return self.put(f"BGE concurrency {index}")
        with ThreadPoolExecutor(max_workers=8) as pool:
            attempted = list(pool.map(write, range(90)))
        kept = set(self.cache.answer_keys())
        index = self.cache.client.zrange(self.cache.index_key, 0, -1, withscores=True)
        self.assertEqual(50, len(kept))
        self.assertEqual(kept, {key for key, _ in index})
        self.assertTrue(kept.issubset(attempted))
        self.assertEqual(50, len({score for _, score in index}))
        self.assertTrue(all(float(self.cache.get(key)["written_at_us"]) == score for key, score in index))
        EVIDENCE["fifo_concurrency"] = {"writers": 8, "attempted": 90, "retained": len(kept)}

    def test_policy_other_keys_never_counted_or_deleted(self):
        other = self.cfg.REDIS_CACHE_NAMESPACE + ":other-business"
        self.cache.client.set(other, "protected", ex=600)
        # 即使索引混入其他 Key，脚本也只能移除其索引项。
        self.cache.client.zadd(self.cache.index_key, {other: 0})
        kept = [self.put(f"Milvus scoped {i}") for i in range(51)]
        self.assertEqual("protected", self.cache.client.get(other))
        self.assertEqual(set(kept[1:]), set(self.cache.answer_keys()))
        self.assertIsNone(self.cache.client.zscore(self.cache.index_key, other))

    def test_policy_migration_uses_original_deadline(self):
        seconds, _ = self.cache.client.time()
        created = seconds - 100
        key = self.cache.make_key("Milvus legacy valid")
        raw = json.dumps({"schema": 1, "answer": ANSWER, "citations": CITATIONS,
                          "created_at": created, "kb_version": self.cache.kb_version})
        self.cache.client.set(key, raw)
        self.cache.client.pexpireat(key, (created + 3600) * 1000)
        result = self.cache.migrate_existing()
        self.assertEqual({"migrated": 1, "skipped": 0, "errors": 0}, result)
        self.assertEqual(raw, self.cache.client.get(key))
        deadline = self.cache.client.execute_command("PEXPIRETIME", key)
        self.assertEqual((created + 604800) * 1000, deadline)
        self.assertLess(self.cache.client.ttl(key), 604800)
        before = self.cache.client.pttl(key)
        self.assertEqual(0, self.cache.migrate_existing()["migrated"])
        self.assertLessEqual(self.cache.client.pttl(key), before)

    def test_policy_migration_does_not_extend_uncertain_or_old_data(self):
        seconds, _ = self.cache.client.time()
        originals = {}
        for name, edits, ttl in (("missing_time", {"created_at": None}, 600),
                                  ("future", {"created_at": seconds + 100}, 600),
                                  ("old", {"created_at": seconds - 604801}, 600),
                                  ("old_version", {"kb_version": "old"}, 600),
                                  ("no_ttl", {}, None), ("inconsistent_ttl", {}, 600)):
            key = self.cache.make_key("Milvus uncertain " + name)
            value = {"schema": 1, "answer": ANSWER, "citations": CITATIONS,
                     "created_at": seconds, "kb_version": self.cache.kb_version}
            value.update(edits)
            raw = json.dumps(value)
            self.cache.client.set(key, raw, ex=ttl)
            originals[key] = (raw, self.cache.client.pttl(key))
        self.assertEqual(0, self.cache.migrate_existing()["migrated"])
        for key, (raw, ttl) in originals.items():
            self.assertEqual(raw, self.cache.client.get(key))
            actual = self.cache.client.pttl(key)
            self.assertEqual(-1, actual) if ttl == -1 else self.assertTrue(0 < actual <= ttl)

    def test_policy_migration_compare_and_set_protects_rewrites(self):
        seconds, _ = self.cache.client.time()
        key = self.cache.make_key("Milvus race")
        raw = json.dumps({"schema": 1, "answer": ANSWER, "citations": CITATIONS,
                          "created_at": seconds, "kb_version": self.cache.kb_version})
        newer = raw + " "
        self.cache.client.set(key, newer, ex=600)
        result = self.cache._fifo_script(keys=[key, self.cache.index_key], args=[
            "migrate", raw, 604800, 50, self.cache.namespace, 3600])
        self.assertEqual(0, result[0])
        self.assertEqual(newer, self.cache.client.get(key))
        self.assertLessEqual(self.cache.client.ttl(key), 600)

    def test_policy_inventory_is_read_only_and_excludes_metadata(self):
        from eval.redis_cache_inventory import inventory
        key = self.put("Milvus inventory")
        self.cache.client.persist(key)
        bad = self.cache.make_key("Milvus malformed")
        self.cache.client.set(bad, "bad JSON", ex=600)
        wrong_type = self.cache.make_key("Milvus list")
        self.cache.client.lpush(wrong_type, "protected")
        original = self.cache.client.get(key)
        stats = inventory(self.cache)
        self.assertEqual(3, stats["qa_live_records"])
        self.assertEqual(1, stats["effective_current_records"])
        self.assertEqual(2, stats["no_ttl_records"])
        self.assertEqual(2, stats["invalid_or_unrecognized_records"])
        self.assertEqual(original, self.cache.client.get(key))
        self.assertEqual(-1, self.cache.client.pttl(key))
        self.assertEqual(1, self.cache.client.llen(wrong_type))
        self.assertEqual({key, bad, wrong_type}, {r["key"] for r in stats["records"]})


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CacheTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    EVIDENCE.update(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                    model="deterministic stub; real Redis/MySQL; no model API")
    out = ROOT / "eval/results" / ("redis_cache_" + time.strftime("%Y%m%d_%H%M%S") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(EVIDENCE, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Evidence:", out)
    sys.exit(not result.wasSuccessful())
