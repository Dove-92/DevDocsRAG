"""使用 Redis 和 JSON 缓存有依据的独立技术问答。"""
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

import redis

from base.logger import logger
from rag_qa.core.history_query import _DEPENDENT, _TOPIC


_CITATION = re.compile(r'[\[【]\s*来源\s*(\d+)\s*[\]】]')


def normalize_question(question):
    # 保留大小写、内部空格及代码字面量，避免把不同代码问题合并。
    return unicodedata.normalize("NFC", question).replace("\r\n", "\n").strip()


def is_independent(question, history):
    if not isinstance(question, str) or not question.strip() or _DEPENDENT.search(question):
        return False
    if not _TOPIC.search(question) and re.match(r"^\s*[A-Za-z_]\w*\s*参数", question):
        return False
    if re.search(r"^\s*(再|具体呢|为什么[？?]?\s*$|怎么做[？?]?\s*$|还有呢|和.+比呢|相比之下)", question):
        return False
    # shortcut: 有历史时仅接收明确技术主题，宁可少命中，避免省略追问跨会话复用。
    return not history or bool(_TOPIC.search(question))


def valid_payload(payload):
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        return False
    answer, citations = payload.get("answer"), payload.get("citations")
    if not isinstance(answer, str) or not answer.strip() or not isinstance(citations, list) or not citations:
        return False
    fields = ("source", "file_path", "repo", "version", "doc_type", "url")
    if any(not isinstance(c, dict) or any(not isinstance(c.get(k), str) for k in fields)
           or not c["source"] or not c["file_path"] for c in citations):
        return False
    references = [int(n) for n in _CITATION.findall(answer)]
    return bool(references) and all(1 <= n <= len(citations) for n in references)


class RedisAnswerCache:
    MAX_ENTRIES = 50

    def __init__(self, config):
        self.ttl = config.REDIS_CACHE_TTL
        self.namespace = config.REDIS_CACHE_NAMESPACE
        self.kb_version = config.REDIS_CACHE_KB_VERSION
        self.index_key = self.namespace + ":fifo"
        self._answer_key = re.compile(re.escape(self.namespace) + r":[0-9a-f]{64}:[0-9a-f]{64}\Z")
        self.client = None
        try:
            self.client = redis.StrictRedis(
                host=config.REDIS_HOST, port=config.REDIS_PORT,
                password=config.REDIS_PASSWORD or None, db=config.REDIS_DB,
                decode_responses=True, socket_connect_timeout=0.3, socket_timeout=0.3,
                retry_on_timeout=False,
            )
            self._fifo_script = self.client.register_script(Path(__file__).with_name("fifo.lua").read_text(encoding="utf-8"))
        except (redis.RedisError, ValueError) as exc:
            logger.warning("qa_cache init_error=%s; fallback=rag", type(exc).__name__)
        names = ("MILVUS_HOST", "MILVUS_PORT", "MILVUS_DATABASE_NAME", "MILVUS_COLLECTION_NAME",
                 "LLM_MODEL", "DASHSCOPE_BASE_URL", "PARENT_CHUNK_SIZE", "CHILD_CHUNK_SIZE",
                 "CHUNK_OVERLAP", "RETRIEVAL_K", "CANDIDATE_M", "RELEVANCE_THRESHOLD",
                 "SUPPORT_JUDGE", "SUPPORT_JUDGE_MAX_CHARS")
        context = {name: getattr(config, name) for name in names}
        context["kb_version"] = self.kb_version
        # 检索权重、模型路径、Prompt 等当前写在源码中；变更源码自动隔离旧缓存。
        root = Path(__file__).resolve().parents[2]
        revision = hashlib.sha256()
        for name in ("qa_system.py", "rag_qa/core/rag_pipeline.py", "rag_qa/core/vector_store.py",
                     "rag_qa/core/prompts.py", "rag_qa/core/strategy_selector.py",
                     "rag_qa/core/history_query.py"):
            revision.update((root / name).read_bytes())
        context["pipeline_revision"] = revision.hexdigest()
        self.context = context
        self._known_conditions = {
            self.make_key("", source)[len(self.namespace) + 1:].split(":")[0]
            for source in [None] + config.VALID_SOURCES
        }

    def make_key(self, question, source_filter=None):
        conditions = dict(self.context, source_filter=source_filter or None)
        digest = hashlib.sha256(json.dumps(conditions, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        question_hash = hashlib.sha256(normalize_question(question).encode()).hexdigest()
        return f"{self.namespace}:{digest}:{question_hash}"

    def answer_keys(self):
        return (key for key in self.client.scan_iter(match=self.namespace + ":*", count=100)
                if self._answer_key.fullmatch(key))

    def current_payload(self, key, payload):
        condition = key[len(self.namespace) + 1:].split(":")[0]
        return (valid_payload(payload) and payload.get("kb_version") == self.kb_version
                and condition in self._known_conditions)

    def migrate_existing(self, previous_ttl=3600):
        """显式维护操作：只迁移能确认时间、版本及原 TTL 的缓存；不复活或覆盖数据。"""
        results = {"migrated": 0, "skipped": 0, "errors": 0}
        if not self.client or self.ttl <= 0:
            return results
        try:
            for key in set(self.answer_keys()):
                try:
                    raw = self.client.get(key)
                    payload = json.loads(raw) if raw else None
                    created = payload.get("created_at") if isinstance(payload, dict) else None
                    if (not self.current_payload(key, payload) or type(created) is not int or created <= 0
                            or "written_at_us" in payload):
                        results["skipped"] += 1
                        continue
                    outcome = self._fifo_script(keys=[key, self.index_key], args=[
                        "migrate", raw, self.ttl, self.MAX_ENTRIES, self.namespace, previous_ttl])
                    results["migrated" if outcome[0] == 1 else "skipped"] += 1
                except (redis.RedisError, ValueError, TypeError, OverflowError) as exc:
                    results["errors"] += 1
                    logger.warning("qa_cache migrate_error=%s", type(exc).__name__)
        except redis.RedisError as exc:
            results["errors"] += 1
            logger.warning("qa_cache migrate_error=%s", type(exc).__name__)
        logger.info("qa_cache migration=%s", results)
        return results

    def get(self, key):
        if not self.client or self.ttl <= 0:
            logger.info("qa_cache bypass=disabled; fallback=rag")
            return None
        try:
            raw = self.client.get(key)
            if raw is None:
                logger.info("qa_cache miss key=%s", key)
                return None
            payload = json.loads(raw)
            if not valid_payload(payload):
                logger.warning("qa_cache invalid_payload key=%s; fallback=rag", key)
                return None
            logger.info("qa_cache hit key=%s", key)
            return payload
        except (redis.RedisError, ValueError, TypeError, OverflowError) as exc:
            logger.warning("qa_cache read_error=%s; fallback=rag", type(exc).__name__)
            return None

    def store(self, key, answer, citations, *, complete, verdict, docs):
        if not self.client or self.ttl <= 0:
            return False
        reason = str((verdict or {}).get("reason", ""))
        if (not complete or not verdict or verdict.get("verdict") != "sufficient"
                or reason in {"disabled", "parse_failed", "keyword_fallback"}
                or reason.startswith("judge_error:") or not docs):
            logger.info("qa_cache skip_write=incomplete_or_unsupported")
            return False
        payload = {"schema": 1, "answer": answer, "citations": citations,
                   "created_at": int(time.time()), "kb_version": self.kb_version}
        evidence = {(d.metadata.get("source"), d.metadata.get("file_path")) for d in docs}
        if not valid_payload(payload) or any((c["source"], c["file_path"]) not in evidence for c in citations):
            logger.info("qa_cache skip_write=invalid_citations")
            return False
        try:
            outcome = self._fifo_script(keys=[key, self.index_key], args=[
                "write", json.dumps(payload, ensure_ascii=False), self.ttl,
                self.MAX_ENTRIES, self.namespace])
            logger.info("qa_cache write key=%s ttl=%s fifo_evicted=%s", key, self.ttl, outcome[1])
            return True
        except redis.RedisError as exc:
            logger.warning("qa_cache write_error=%s; fallback=rag", type(exc).__name__)
            return False
