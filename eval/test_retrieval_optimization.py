"""离线测试：改写门控/回退、生产接入和实验指标，不调用 API/Milvus。"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.test_context_assembly import (load_module_file, load_pipeline_without_startup,
                                          load_split_documents, load_vector_store_class)
history_module = load_module_file("history_regression", "rag_qa/core/history_query.py")
necessary_history, rewrite_query = history_module.necessary_history, history_module.rewrite_query
from eval.four_optimization_experiments import retrieval_metrics


class HistoryQueryTests(unittest.TestCase):
    def setUp(self):
        self.history = [{"question": "Milvus HNSW 是什么？", "answer": "图索引，包含 M 参数。"}]

    def test_independent_and_topic_switch_skip_llm(self):
        llm = Mock(side_effect=AssertionError("independent query called LLM"))
        for q in ("Milvus 如何创建 Collection？", "Transformers 的 tokenizer 怎么用？"):
            result = rewrite_query(q, self.history, llm)
            self.assertEqual(q, result["retrieval_query"])
            self.assertEqual([], result["history"])
        llm.assert_not_called()

    def test_multiturn_and_pronoun(self):
        for q in ("它的 M 参数有什么作用？", "那它会影响内存吗？", "M 参数有什么作用？"):
            llm = Mock(return_value=json.dumps({"query": "Milvus HNSW " + q}))
            result = rewrite_query(q, self.history * 3, llm)
            self.assertEqual("rewritten", result["status"])
            self.assertEqual(q, result["original_query"])
            self.assertIn("Milvus HNSW", result["retrieval_query"])
            self.assertEqual(1, llm.call_count)

    def test_failures_preserve_original(self):
        q = "它的 M 参数有什么作用？"
        for raw in ("", "not json", '{"query":null}', '{"query":"其他问题"}',
                    json.dumps({"query": "M" * 1001})):
            result = rewrite_query(q, self.history, lambda _: raw)
            self.assertEqual(q, result["retrieval_query"])
            self.assertEqual("fallback", result["status"])
        result = rewrite_query(q, self.history, Mock(side_effect=TimeoutError()))
        self.assertEqual(q, result["retrieval_query"])

    def test_no_history_no_rewrite(self):
        llm = Mock(side_effect=AssertionError())
        for history in (None, {}, [{"question": 4}], [{"question": "q", "answer": None}]):
            self.assertEqual("independent", rewrite_query("它是什么？", history, llm)["status"])
        llm.assert_not_called()

    def test_history_budget_and_recent_turns(self):
        history = [{"question": str(i) * 1000, "answer": "a" * 4000} for i in range(10)]
        turns = necessary_history(history)
        self.assertLessEqual(len(turns), 5)
        self.assertLessEqual(sum(len(h["question"]) + len(h["answer"]) for h in turns), 5000)
        self.assertTrue(turns[-1]["question"].startswith("9"))

    def test_metrics_match_existing_chunk_rank_semantics(self):
        top = [{"source": "m", "file_path": "x"}] * 3 + [{"source": "m", "file_path": "y"}]
        metric = retrieval_metrics(top, ["m:y", "m:z"])
        self.assertTrue(metric["recall5"])
        self.assertEqual(0.25, metric["mrr10"])
        self.assertEqual(0.5, metric["document_coverage5"])


class ProductionIntegrationTests(unittest.TestCase):
    def test_stream_rewrite_and_fallback_reach_retrieval(self):
        from eval.test_supportability import build_rag, docs_two
        for text, expected in ((json.dumps({"query": "Milvus HNSW 的 M 参数有什么作用？"}),
                                "Milvus HNSW 的 M 参数有什么作用？"),
                               ("模型调用出错", "它的 M 参数有什么作用？")):
            rag, _ = build_rag(docs_two(), '{"verdict":"sufficient"}', "答案")
            original_llm = rag.llm
            rag.llm = lambda prompt: iter(text) if "历史感知检索问题改写器" in prompt else original_llm(prompt)
            rag.vector_store.hybrid_search_with_rerank = Mock(return_value=docs_two())
            rag.generate_answer("它的 M 参数有什么作用？", history=[
                {"question": "Milvus HNSW 是什么？", "answer": "图索引"}])
            self.assertEqual(expected, rag.vector_store.hybrid_search_with_rerank.call_args.args[0])

    def test_split_same_snapshot_preserves_parent_structure(self):
        from langchain_core.documents import Document
        split_documents = load_split_documents()
        docs = [Document(page_content=("A paragraph of technical documentation. " * 50),
                         metadata={"source": "milvus", "file_path": "test.md"})]
        groups = [split_documents(docs, 1200, child, 50) for child in (150, 300, 400)]
        parents = [{(d.metadata["parent_id"], d.metadata["parent_content"]) for d in g} for g in groups]
        self.assertEqual(parents[0], parents[1])
        self.assertEqual(parents[1], parents[2])
        self.assertGreater(len(groups[0]), len(groups[2]))
        with self.assertRaises(ValueError):
            split_documents(docs, 1200, 50, 50)

    def test_rewritten_query_reaches_classifier_retrieval_gate_and_judge(self):
        from eval.test_supportability import build_rag, docs_two
        rag, _ = build_rag(docs_two(), '{"verdict":"sufficient"}', "答案[来源1]")
        original_llm = rag.llm
        rewritten = "Milvus HNSW 的 M 参数有什么作用？"
        prompts, queries, judged = [], [], []

        def llm(prompt):
            prompts.append(prompt)
            if "历史感知检索问题改写器" in prompt:
                return json.dumps({"query": rewritten}, ensure_ascii=False)
            return original_llm(prompt)

        rag.llm = llm
        rag.query_classifier.predict_category = Mock(return_value="专业咨询")
        original_search = rag.vector_store.hybrid_search_with_rerank
        rag.vector_store.hybrid_search_with_rerank = lambda q, **kw: (queries.append((q, kw)) or original_search(q, **kw))
        original_gate = rag.vector_store.max_relevance_score
        rag.vector_store.max_relevance_score = Mock(side_effect=original_gate)
        original_judge = rag.assess_support
        rag.assess_support = lambda q, c: (judged.append(q) or original_judge(q, c))
        answer = rag.generate_answer("它的 M 参数有什么作用？", source_filter="milvus",
                                     history=[{"question": "Milvus HNSW 是什么？", "answer": "图索引"}])
        self.assertEqual("答案[来源1]", answer)
        rag.query_classifier.predict_category.assert_called_once_with(rewritten)
        self.assertEqual(rewritten, queries[0][0])
        self.assertEqual("milvus", queries[0][1]["source_filter"])
        self.assertEqual(rewritten, rag.vector_store.max_relevance_score.call_args.args[0])
        self.assertEqual([rewritten], judged)
        self.assertIn("它的 M 参数有什么作用？", prompts[-1])
        self.assertIn("Milvus HNSW 是什么？", prompts[-1])
        self.assertIn(rewritten, prompts[-1])

    def test_experimental_ranker_defaults_and_embedding_reuse(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from pymilvus import RRFRanker
        config = SimpleNamespace(**vars(load_pipeline_without_startup()['conf']),
                                 MILVUS_COLLECTION_NAME='test', MILVUS_HOST='test',
                                 MILVUS_PORT=0, MILVUS_DATABASE_NAME='test')
        VectorStore = load_vector_store_class(config)
        store = VectorStore.__new__(VectorStore)
        store.collection_name = "test"
        store.embedding_function = Mock(return_value={"dense": np.ones((1, 3)), "sparse": csr_matrix([[0, 1, 0]])})
        store.client = Mock()
        store.client.hybrid_search.return_value = [[{"id": "id", "distance": 1,
                                                    "entity": {"source": "milvus", "file_path": "x"}}]]
        store.retrieve_top_k("q")
        self.assertEqual([1.0, 0.7], store.client.hybrid_search.call_args.kwargs["ranker"].dict()["params"]["weights"])
        embeddings = store.embedding_function.return_value
        store.embedding_function.reset_mock()
        store.retrieve_top_k("q", ranker=RRFRanker(k=60), query_embeddings=embeddings)
        store.embedding_function.assert_not_called()
        self.assertEqual("rrf", store.client.hybrid_search.call_args.kwargs["ranker"].dict()["strategy"])


if __name__ == "__main__":
    unittest.main()
