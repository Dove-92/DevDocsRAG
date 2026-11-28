"""指标口径使用合成数据；真实数据保护仅在显式提供私有材料时运行。"""
import copy
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import unittest

from devdocs_evaluation_data import (CATEGORIES, latency_stats, load_catalog, load_jsonl,
                                     parent_key, ranked_metrics, validate_dataset)

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads((ROOT / "eval/fixtures/retrieval_cases.json").read_text(encoding="utf-8"))
        cls.samples = [cls.fixture["metric_sample"]]
        cls.catalog = cls.fixture["metric_catalog"]

    def test_strict_recall_is_not_hit_rate(self):
        metrics = ranked_metrics(["a", "b", "b", "c"], {"b", "c", "d"})
        self.assertAlmostEqual(2 / 3, metrics["recall_at_5"])
        self.assertEqual(1, metrics["hit_at_5"])
        self.assertEqual(0.5, metrics["mrr_at_10"])
        expected = (1 / math.log2(3) + 1 / math.log2(5)) / sum(1 / math.log2(i+2) for i in range(3))
        self.assertAlmostEqual(expected, metrics["ndcg_at_10"])

    def test_no_answer_has_no_retrieval_denominator(self):
        self.assertTrue(all(v is None for v in ranked_metrics(["a"], []).values()))
        final = ranked_metrics(["a", "b"], {"a", "b", "c"}, recall_k=2, ranking_k=2)
        self.assertEqual(1, final["ndcg_at_2"])
        self.assertAlmostEqual(2/3, final["recall_at_2"])

    def test_parent_id_collision_is_disambiguated(self):
        left = dict(source="a", file_path="x", parent_id="doc_0_parent_0", parent_content="same")
        right = dict(left, source="b")
        self.assertNotEqual(parent_key(left), parent_key(right))
        self.assertEqual(0, ranked_metrics([parent_key(left)], {parent_key(right)})["hit_at_5"])

    def test_real_dataset_distribution_and_native_ids(self):
        dataset = os.getenv("DEVDOCS_EVAL_DATASET")
        catalog = os.getenv("DEVDOCS_EVAL_CATALOG")
        if not dataset or not catalog:
            self.skipTest("Private integration: explicitly provide DEVDOCS_EVAL_DATASET and DEVDOCS_EVAL_CATALOG")
        samples, records = load_jsonl(dataset), load_catalog(catalog)
        self.assertEqual(CATEGORIES, Counter(s["category"] for s in samples))
        self.assertEqual({"dev": 70, "test": 30}, Counter(s["split"] for s in samples))
        self.assertEqual(95, sum(s["answerable"] for s in samples))
        self.assertTrue(validate_dataset(samples, records))
        self.assertTrue(all(hashlib.md5(r["text"].encode()).hexdigest() == key for key, r in records.items()))

    def test_fabricated_chunk_id_is_rejected(self):
        if self.catalog is None:
            self.skipTest("Generate a readonly snapshot and set DEVDOCS_EVAL_CATALOG")
        sample = copy.deepcopy(self.samples[0])
        sample["relevant_chunk_ids"].append("not-a-real-milvus-id")
        with self.assertRaises(AssertionError):
            validate_dataset([sample], self.catalog)

    def test_protected_evaluation_files_preserved(self):
        environment = os.getenv("DEVDOCS_EVAL_PROTECTION")
        if not environment:
            self.skipTest("Explicitly provide DEVDOCS_EVAL_PROTECTION for source/input hash checks")
        protected = json.loads(Path(environment).read_text(encoding="utf-8"))["protected_files"]
        for name, expected in protected.items():
            self.assertEqual(expected, hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), name)

    def test_p95_nearest_rank(self):
        stats = latency_stats(list(range(1, 101)))
        self.assertEqual(95, stats["p95_ms"])
        self.assertEqual(50.5, stats["mean_ms"])
        self.assertIsNone(latency_stats([])["p95_ms"])

    def test_answer_scoring_separates_core_completeness_and_unique_citations(self):
        from devdocs_evaluation_data import annotation_parent_key
        from score_devdocs_answers import score
        sample = self.samples[0]
        parent = sample["relevant_documents"][0]
        response = {"id": sample["id"], "answer": "说明[来源1][来源1]",
                    "context_parent_keys": [list(annotation_parent_key(parent))],
                    "citations": [{"source": parent["source"], "file_path": parent["file_path"]}]}
        review = {"id": sample["id"], "correctness": 1, "covered_points": [True, False], "reason": "test"}
        result = score([sample], [response], [review])["all"]
        self.assertEqual(1, result["core_correct_rate"])
        self.assertEqual(0, result["fully_correct_rate"])
        self.assertEqual(0.5, result["completeness_mean"])
        self.assertEqual(1, result["cited_units"])
        self.assertEqual(1, result["citation_gold_parent_precision"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
