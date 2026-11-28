"""合成夹具验证父块组装；执行生产方法，不加载模型、不连接数据库、不调用 API。"""
import ast
import configparser
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "rag_qa/core/rag_pipeline.py"
FIXTURE = ROOT / "eval/fixtures/retrieval_cases.json"


def load_module_file(name, relative_path):
    """Load a leaf module without importing package startup or opening a log."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pipeline_without_startup():
    # 执行源码中的原始类/函数，跳过模块顶层的模型加载和服务初始化。
    tree = ast.parse(PIPELINE.read_text(encoding="utf-8"))
    constants = {"_NO_CONTEXT_NOTE", "_INSUFFICIENT_NOTE", "_CITE_RE"}
    nodes = [node for node in tree.body if (
        isinstance(node, ast.ClassDef) and node.name == "RAGSystem"
        or isinstance(node, ast.FunctionDef) and node.name == "sanitize_citations"
        or isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants for target in node.targets))]
    ini = configparser.ConfigParser(interpolation=None)
    ini.read(ROOT / "config.example.ini", encoding="utf-8")
    conf = SimpleNamespace(
        RELEVANCE_THRESHOLD=ini.getfloat("retrieval", "relevance_threshold"),
        RETRIEVAL_K=ini.getint("retrieval", "retrieval_k"),
        CANDIDATE_M=ini.getint("retrieval", "candidate_m"),
        SUPPORT_JUDGE=ini.getboolean("retrieval", "support_judge"),
        SUPPORT_JUDGE_MAX_CHARS=ini.getint("retrieval", "support_judge_max_chars"),
    )
    history = load_module_file("offline_history", "rag_qa/core/history_query.py")
    prompts = load_module_file("offline_prompts", "rag_qa/core/prompts.py")
    namespace = dict(re=re, json=json, time=time, logger=Mock(), conf=conf,
                     rewrite_query=history.rewrite_query, RAGPrompts=prompts.RAGPrompts)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PIPELINE), "exec"), namespace)
    return namespace


def load_split_documents():
    from langchain_text_splitters import MarkdownTextSplitter
    splitter = load_module_file("offline_splitter", "rag_qa/text_splitters/chinese_recursive.py")
    conf = SimpleNamespace(PARENT_CHUNK_SIZE=1200, CHILD_CHUNK_SIZE=300, CHUNK_OVERLAP=50)
    path = ROOT / "rag_qa/core/document_processor.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "split_documents")
    namespace = dict(conf=conf, os=os, logger=Mock(), MarkdownTextSplitter=MarkdownTextSplitter,
                     ChineseRecursiveTextSplitter=splitter.ChineseRecursiveTextSplitter)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["split_documents"]


def load_vector_store_class(conf):
    import numpy as np
    from pymilvus import AnnSearchRequest, WeightedRanker
    from langchain_core.documents import Document
    path = ROOT / "rag_qa/core/vector_store.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.ClassDef) and n.name == "VectorStore")
    namespace = dict(conf=conf, np=np, AnnSearchRequest=AnnSearchRequest,
                     WeightedRanker=WeightedRanker, Document=Document, logger=Mock())
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["VectorStore"]


class ParentContextDedupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.production = load_pipeline_without_startup()
        wanted = {"ddv1_006", "ddv1_030", "ddv1_046", "ddv1_079"}
        records = json.loads(FIXTURE.read_text(encoding="utf-8"))["records"]
        cls.records = {sid: row for sid, row in records.items() if sid in wanted}
        if set(cls.records) != wanted:
            raise AssertionError("Required synthetic regression cases are missing")
        spec = importlib.util.spec_from_file_location("parent_dedup_prompts", ROOT / "rag_qa/core/prompts.py")
        prompts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prompts)
        cls.prompts = prompts.RAGPrompts
        cls.production["RAGPrompts"] = cls.prompts

    def make_rag(self, docs):
        rag = self.production["RAGSystem"].__new__(self.production["RAGSystem"])
        rag.retrieve_and_merge = Mock(return_value=list(docs))
        rag.vector_store = SimpleNamespace(max_relevance_score=Mock(return_value=0.9))
        rag.strategy_selector = SimpleNamespace(select_strategy=Mock(return_value="直接检索"))
        rag.last_citations = []
        rag.last_context_docs = []
        return rag

    @staticmethod
    def doc(text, parent_id="p1", file_path="same.md", source="milvus"):
        return SimpleNamespace(page_content=text, metadata=dict(
            parent_id=parent_id, file_path=file_path, source=source,
            repo="example/repo", version="v1", doc_type="markdown"))

    def recorded_docs(self, sid):
        record = self.records[sid]
        self.assertEqual(1, len(record["actual_routes"]))
        parents = {}
        for branch in record["hybrid_lists"]:
            for hit in branch:
                md = hit["entity"]
                key = (md["source"], md["file_path"], md["parent_id"],
                       hashlib.sha256(md["parent_content"].encode()).hexdigest())
                parents[key] = md
        docs = [SimpleNamespace(page_content=parents[tuple(key)]["parent_content"],
                                metadata=dict(parents[tuple(key)]))
                for key in record["actual_routes"][0]["parent_keys"]]
        self.assertEqual(2, len(docs))
        self.assertEqual(docs[0].metadata["file_path"], docs[1].metadata["file_path"])
        self.assertNotEqual(docs[0].metadata["parent_id"], docs[1].metadata["parent_id"])
        self.assertNotEqual(docs[0].page_content, docs[1].page_content)
        return docs

    def assert_record_kept(self, sid, restored_parent_id, evidence):
        docs = self.recorded_docs(sid)
        self.assertEqual(restored_parent_id, docs[1].metadata["parent_id"])
        self.assertIn(evidence, docs[1].page_content)
        rag = self.make_rag(docs)
        query = self.records[sid]["question"]
        context, citations, retained = rag.prepare_context(query, source_filter=None, strategy="直接检索")
        self.assertEqual(docs, retained)
        self.assertEqual(2, len(citations))
        self.assertIn(evidence, context)
        rag.retrieve_and_merge.assert_called_once_with(query, source_filter=None, strategy="直接检索")
        rag.vector_store.max_relevance_score.assert_called_once_with(query, docs)
        for i, doc in enumerate(docs, 1):
            md = doc.metadata
            self.assertIn(f"[来源{i}] {md['file_path']}\n{doc.page_content}", context)
            self.assertEqual(dict(source=md["source"], file_path=md["file_path"], repo=md["repo"],
                                  version=md["version"], doc_type=md["doc_type"],
                                  url=f"https://github.com/{md['repo']}"), citations[i-1])
        self.assertLess(context.index("[来源1]"), context.index("[来源2]"))
        self.assertIs(citations, rag.last_citations)
        self.assertIs(retained, rag.last_context_docs)

    def test_same_file_distinct_bodies_case_006(self):
        self.assert_record_kept("ddv1_006", "doc_130_parent_4", "fixture consistency marker")

    def test_same_file_distinct_bodies_case_030(self):
        self.assert_record_kept("ddv1_030", "doc_72_parent_55", 'fixture strategy marker')
        self.assertIn('distinct second context', self.recorded_docs("ddv1_030")[1].page_content)

    def test_same_file_distinct_bodies_case_046(self):
        self.assert_record_kept("ddv1_046", "doc_36_parent_0", "fixture language marker")
        self.assertIn("distinct second context", self.recorded_docs("ddv1_046")[1].page_content)

    def test_same_file_distinct_bodies_case_079(self):
        self.assert_record_kept("ddv1_079", "doc_139_parent_11", 'fixture quantization marker')

    def test_exact_body_duplicates_keep_first_source_mapping(self):
        first = self.doc("same body", file_path="first.md")
        duplicate = self.doc("same body", parent_id="other", file_path="other.md", source="bge")
        last = self.doc("different body", parent_id="last", file_path="last.md")
        context, citations, retained = self.make_rag([first, duplicate, last]).prepare_context("q")
        self.assertEqual([first, last], retained)
        self.assertEqual(["first.md", "last.md"], [c["file_path"] for c in citations])
        self.assertEqual(1, context.count("same body"))
        self.assertIn("[来源2] last.md\ndifferent body", context)
        self.assertNotIn("[来源3]", context)

    def test_identical_body_with_different_parent_ids_is_duplicate(self):
        first = self.doc("same body", parent_id="p1")
        second = self.doc("same body", parent_id="p2")
        _, citations, retained = self.make_rag([first, second]).prepare_context("q")
        self.assertEqual([first], retained)
        self.assertEqual(1, len(citations))

    def test_different_body_with_same_parent_id_is_not_duplicate(self):
        docs = [self.doc("first version"), self.doc("different version")]
        self.assertEqual(docs, self.make_rag(docs).prepare_context("q")[2])

    def test_code_whitespace_is_not_normalized_for_deduplication(self):
        docs = [self.doc("if ok:\n    run()", "p1"), self.doc("if ok:\nrun()", "p2")]
        self.assertEqual(docs, self.make_rag(docs).prepare_context("q")[2])

    def test_empty_result_clears_previous_context_and_citations(self):
        rag = self.make_rag([])
        rag.last_citations = [{"file_path": "old.md"}]
        rag.last_context_docs = [self.doc("old")]
        context, citations, docs = rag.prepare_context("q")
        self.assertEqual(self.production["_NO_CONTEXT_NOTE"], context)
        self.assertEqual([], citations)
        self.assertEqual([], docs)
        rag.vector_store.max_relevance_score.assert_not_called()

    def test_relevance_gate_still_blocks_below_configured_threshold(self):
        docs = self.recorded_docs("ddv1_030")
        rag = self.make_rag(docs)
        threshold = self.production["conf"].RELEVANCE_THRESHOLD
        self.assertGreater(threshold, 0)
        rag.vector_store.max_relevance_score.return_value = threshold - 0.01
        with patch.object(self.production["conf"], "SUPPORT_JUDGE", False):
            _, citations, retained = rag.prepare_context("q")
        self.assertEqual([], citations)
        self.assertEqual([], retained)
        rag.vector_store.max_relevance_score.assert_called_once_with("q", docs)

    def test_retrieval_uses_configured_top_k_and_final_limit(self):
        docs = self.recorded_docs("ddv1_006")
        rag = self.make_rag(docs)
        del rag.retrieve_and_merge  # 使用原样生产retrieve_and_merge，而非回放替身。
        candidates = docs + [self.doc(f"extra {i}", f"p{i}") for i in range(8)]
        rag.vector_store.hybrid_search_with_rerank = Mock(return_value=candidates)
        context, _, retained = rag.prepare_context("q", source_filter="milvus", strategy="直接检索")
        self.assertEqual(candidates[:self.production["conf"].CANDIDATE_M], retained)
        self.assertNotIn("extra 7", context)
        rag.vector_store.hybrid_search_with_rerank.assert_called_once_with(
            "q", k=self.production["conf"].RETRIEVAL_K, source_filter="milvus")

    def generate_with_judge(self, sid, verdict):
        docs = self.recorded_docs(sid)
        rag = self.make_rag(docs)
        rag.query_classifier = SimpleNamespace(predict_category=lambda _: "专业咨询")
        rag.rag_prompt = self.prompts.rag_prompt()
        self.assertTrue(self.production["conf"].SUPPORT_JUDGE)
        self.production["rewrite_query"] = lambda query, history, llm: dict(
            retrieval_query=query, history=history or [], status="independent")
        calls = []
        def offline_llm(prompt):
            calls.append(prompt)
            if "检索证据充分性判定器" in prompt:
                return iter([json.dumps(dict(verdict=verdict, reason="offline fixture", missing=""))])
            return iter(["答案[来", "源2]", "[来源9]"])
        rag.llm = Mock(side_effect=offline_llm)
        answer = "".join(rag.generate_answer(self.records[sid]["question"]))
        self.assertEqual(2, len(calls))
        self.assertTrue(all(doc.page_content in calls[0] for doc in docs))
        return rag, calls[1], answer, docs

    def test_actual_generation_prompt_and_stream_citations_keep_both_parents(self):
        for sid in self.records:
            with self.subTest(case=sid):
                rag, prompt, answer, docs = self.generate_with_judge(sid, "sufficient")
                self.assertTrue(all(doc.page_content in prompt for doc in docs))
                self.assertEqual(2, len(rag.last_citations))
                self.assertEqual("答案[来源2]", answer)

    def test_support_judge_still_can_clear_insufficient_context(self):
        rag, prompt, answer, docs = self.generate_with_judge("ddv1_006", "insufficient")
        self.assertTrue(all(doc.page_content not in prompt for doc in docs))
        self.assertEqual([], rag.last_citations)
        self.assertEqual("答案", answer)

    def test_partial_judgment_preserves_both_parents(self):
        rag, prompt, answer, docs = self.generate_with_judge("ddv1_006", "partial")
        self.assertTrue(all(doc.page_content in prompt for doc in docs))
        self.assertIn("只包含部分信息", prompt)
        self.assertEqual(2, len(rag.last_citations))
        self.assertEqual("答案[来源2]", answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
