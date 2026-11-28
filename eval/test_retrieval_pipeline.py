"""合成夹具的离线回归；执行生产方法，不加载模型、不连接数据库。"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import csr_matrix
from pymilvus import AnnSearchRequest, WeightedRanker
from langchain_core.documents import Document

from eval.test_context_assembly import load_pipeline_without_startup, ROOT, FIXTURE


class FinalRetrievalFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = load_pipeline_without_startup()
        spec = importlib.util.spec_from_file_location('final_prompts', ROOT / 'rag_qa/core/prompts.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.env['RAGPrompts'] = module.RAGPrompts
        cls.rows = json.loads(FIXTURE.read_text(encoding='utf8'))['records']
        tree = ast.parse((ROOT / 'rag_qa/core/vector_store.py').read_text(encoding='utf8'))
        config = SimpleNamespace(**vars(cls.env['conf']), MILVUS_COLLECTION_NAME='test',
                                 MILVUS_HOST='test', MILVUS_PORT=0, MILVUS_DATABASE_NAME='test')
        env = dict(conf=config, np=np, AnnSearchRequest=AnnSearchRequest, WeightedRanker=WeightedRanker,
                   Document=Document, logger=Mock())
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'VectorStore'],
                                type_ignores=[]), 'vector_store.py', 'exec'), env)
        cls.store_class, cls.store_conf = env['VectorStore'], config

    def rag(self):
        obj = self.env['RAGSystem'].__new__(self.env['RAGSystem'])
        obj.vector_store = SimpleNamespace(reranker=SimpleNamespace(predict=Mock()),
                                          hybrid_search_with_rerank=Mock(), max_relevance_score=Mock(return_value=.01))
        obj.strategy_selector = SimpleNamespace(select_strategy=Mock(return_value='子查询检索'))
        return obj

    @staticmethod
    def docs(row, keys):
        pool = {}
        for branch in row['hybrid_lists']:
            for hit in branch:
                e = hit['entity']
                key = (e['source'], e['file_path'], e['parent_id'], hashlib.sha256(e['parent_content'].encode()).hexdigest())
                pool[key] = Document(page_content=e['parent_content'], metadata=e)
        return [pool[tuple(k)] for k in keys]

    def test_synthetic_late_branches_compete_before_global_cut(self):
        for sid, target in [('ddv1_060', 'doc_89_parent_8'), ('ddv1_067', 'doc_50_parent_12')]:
            with self.subTest(id=sid):
                row = self.rows[sid]
                # 合成分支和可控分数，只验证后置证据保留，不作真实效果指标。
                valid = [r for r in row['actual_routes'] if r['query'].strip(' :：') != '子查询']
                rag = self.rag()
                rag.llm = Mock(return_value='**子查询:**\n' + '\n'.join(f'{i+1}. {r["query"]}' for i, r in enumerate(valid)))
                rag.vector_store.hybrid_search_with_rerank.side_effect = [[]] + [self.docs(row, r['parent_keys']) for r in valid]
                rag.vector_store.reranker.predict.side_effect = lambda pairs: [1 if target in next(
                    (e['entity']['parent_id'] for b in row['hybrid_lists'] for e in b if e['entity']['parent_content'] == p[1]), '') else .1
                    for p in pairs]
                docs = rag.retrieve_and_merge(row['question'], source_filter='milvus', strategy='子查询检索')
                self.assertEqual(target, docs[0].metadata['parent_id'])
                calls = rag.vector_store.hybrid_search_with_rerank.call_args_list
                self.assertTrue(all(c.kwargs['source_filter'] == 'milvus' for c in calls))
                self.assertNotIn('子查询:', [c.args[0] for c in calls])
                self.assertTrue(all(pair[0] == row['question'] for pair in rag.vector_store.reranker.predict.call_args.args[0]))

    def test_query_parser_skips_headings_bullets_duplicates_and_fences(self):
        rag = self.rag()
        rag.llm = Mock(return_value='子查询：\n**子查询**：\n## Subqueries:\n```text\n1. HNSW M?\n- HNSW ef?\nHNSW M?\n```')
        rag.vector_store.hybrid_search_with_rerank.return_value = []
        self.assertEqual([], rag._retrieve_with_subqueries('q'))
        self.assertEqual(['q', 'HNSW M?', 'HNSW ef?'], [c.args[0] for c in rag.vector_store.hybrid_search_with_rerank.call_args_list])

    def test_heading_only_falls_back_to_original_with_source_filter(self):
        rag = self.rag()
        rag.llm = Mock(return_value='**子查询:**\n```\n```')
        rag.vector_store.hybrid_search_with_rerank.return_value = []
        rag._retrieve_with_subqueries('original', 'bge')
        rag.vector_store.hybrid_search_with_rerank.assert_called_once_with('original', k=self.env['conf'].RETRIEVAL_K, source_filter='bge')

    def test_strategy_source_filters_are_not_lost(self):
        for strategy, method in [('子查询检索', '_retrieve_with_subqueries'),
                                 ('假设问题检索', '_retrieve_with_hyde'), ('回溯问题检索', '_retrieve_with_backtracking')]:
            rag = self.rag()
            setattr(rag, method, Mock(return_value=[]))
            rag.retrieve_and_merge('q', 'bge', strategy)
            getattr(rag, method).assert_called_once_with('q', source_filter='bge')

    def test_all_dense_entry_points_pass_nprobe_to_sdk(self):
        for method in ('retrieve_top_k', 'hybrid_search_with_rerank', 'hybrid_search_with_rerank_scored'):
            store = self.store_class.__new__(self.store_class)
            store.collection_name = 'test'
            store.client = Mock()
            store.client.hybrid_search.return_value = [[]]
            store.embedding_function = Mock(return_value=dict(dense=np.ones((1, 3)), sparse=csr_matrix([[0, 1, 0]])))
            getattr(store, method)('query')
            args = store.client.hybrid_search.call_args.kwargs
            self.assertEqual({'metric_type': 'IP', 'params': {'nprobe': 10}}, args['reqs'][0].param)
            self.assertEqual([1., .7], args['ranker'].dict()['params']['weights'])
            expected = self.store_conf.RETRIEVAL_K if method == 'retrieve_top_k' else 2 * self.store_conf.RETRIEVAL_K
            self.assertEqual(expected, args['limit'])
            self.assertTrue(all(r.limit == self.store_conf.RETRIEVAL_K for r in args['reqs']))

    def test_reranker_equal_scores_are_stable_without_comparing_documents(self):
        store = self.store_class.__new__(self.store_class)
        store.collection_name = 'test'
        store.embedding_function = Mock(return_value=dict(dense=np.ones((1, 3)), sparse=csr_matrix([[0, 1, 0]])))
        store.client = Mock()
        store.client.hybrid_search.return_value = [[dict(entity=dict(text=t, parent_content=t, parent_id=t)) for t in ('first', 'second')]]
        store.reranker = SimpleNamespace(predict=Mock(return_value=[.5, .5]))
        self.assertEqual(['first', 'second'], [d.page_content for d in store.hybrid_search_with_rerank('q')])

    def test_single_road_evidence_outside_fused_top_ten_reaches_reranker(self):
        store = self.store_class.__new__(self.store_class)
        store.collection_name = 'test'
        store.embedding_function = Mock(return_value=dict(dense=np.ones((1, 3)), sparse=csr_matrix([[0, 1, 0]])))
        pool = [dict(entity=dict(text=str(i), parent_content=str(i), parent_id=str(i))) for i in range(20)]
        store.client = SimpleNamespace(hybrid_search=lambda **kw: [pool[:kw['limit']]])
        store.reranker = SimpleNamespace(predict=lambda pairs: [1. if p[1] == '19' else .1 for p in pairs])
        self.assertEqual('19', store.hybrid_search_with_rerank('q')[0].metadata['parent_id'])

    def test_synthetic_rank_six_seven_survives_final_parent_limit(self):
        # 使用合成候选及构造分数验证 M=2 / 7 边界，不作线上质量指标。
        fixture = json.loads(FIXTURE.read_text(encoding='utf8'))
        cases = {r['id']: r for r in fixture['rank_cases']}
        for sid, target, position in [('ddv1_026', 'doc_203_parent_6', 6),
                                      ('ddv1_032', 'doc_72_parent_50', 6),
                                      ('ddv1_050', 'doc_193_parent_3', 7)]:
            with self.subTest(id=sid):
                row = self.rows[sid]
                parents = cases[sid]['parents']
                self.assertEqual(target, parents[position-1]['parent_id'])
                scores = {p['parent_content']: p['score'] for p in parents}
                store = self.store_class.__new__(self.store_class)
                store.collection_name = 'test'
                store.embedding_function = Mock(return_value=dict(dense=np.ones((1, 3)), sparse=csr_matrix([[0, 1, 0]])))
                store.client = Mock()
                store.client.hybrid_search.return_value = [[]]
                store._get_unique_parent_docs = Mock(return_value=[Document(page_content=p['parent_content'], metadata=p)
                                                                  for p in reversed(parents)])
                store.reranker = SimpleNamespace(predict=lambda pairs: [scores[p[1]] for p in pairs])
                with patch.object(self.store_conf, 'CANDIDATE_M', 2):
                    self.assertNotIn(target, [d.metadata['parent_id'] for d in store.hybrid_search_with_rerank(row['question'])])
                with patch.object(self.store_conf, 'CANDIDATE_M', 7):
                    self.assertIn(target, [d.metadata['parent_id'] for d in store.hybrid_search_with_rerank(row['question'])])

    def test_support_judge_reads_all_five_numbered_parents(self):
        rag = self.rag()
        docs = [Document(page_content=str(i) + 'x' * 1199,
                         metadata=dict(source='milvus', file_path='a' * 101)) for i in range(5)]
        rag.retrieve_and_merge = Mock(return_value=docs)
        context, _, retained = rag.prepare_context('q')
        self.assertEqual(5, len(retained))
        self.assertEqual(0, self.env['conf'].SUPPORT_JUDGE_MAX_CHARS)
        rag.llm = Mock(return_value='{"verdict":"sufficient"}')
        rag.assess_support('q', context)
        prompt = rag.llm.call_args.args[0]
        self.assertIn('[来源5]', prompt)
        self.assertTrue(all(d.page_content in prompt for d in docs))

    def test_multibranch_preserves_each_selected_parent_after_global_rerank(self):
        rag = self.rag()
        docs = [Document(page_content=str(i) + 'x' * 1199,
                         metadata=dict(source='milvus', file_path=f'{i}.md', parent_id=str(i))) for i in range(12)]
        rag._retrieve_with_subqueries = Mock(return_value=docs)
        context, citations, retained = rag.prepare_context('q', strategy='子查询检索')
        self.assertEqual(docs, retained)
        self.assertEqual(12, len(citations))
        rag.llm = Mock(return_value='{"verdict":"partial"}')
        rag.assess_support('q', context)
        self.assertTrue(all(d.page_content in rag.llm.call_args.args[0] for d in docs))

    def test_low_score_evidence_kept_for_support_judge_and_cleared_when_disabled(self):
        rag = self.rag()
        evidence = Document(page_content='explicit fact', metadata=dict(file_path='README.md', source='bge'))
        rag.retrieve_and_merge = Mock(return_value=[evidence])
        with patch.object(self.env['conf'], 'SUPPORT_JUDGE', True):
            self.assertEqual([evidence], rag.prepare_context('q')[2])
        with patch.object(self.env['conf'], 'SUPPORT_JUDGE', False):
            self.assertEqual([], rag.prepare_context('q')[2])

    def test_generation_and_judge_rules_distinguish_stage_defaults_and_sources(self):
        prompts = self.env['RAGPrompts']
        rendered = prompts.rag_prompt().format(context='[来源1] evidence', history='', question='q')
        self.assertIn('用户输入、模型输出、工具结果', rendered)
        self.assertIn('成功返回内容的配置不能证明错误反馈', rendered)
        self.assertIn('仅同主题或同文件不构成依据', rendered)
        self.assertIn('默认错误反馈', prompts.support_judge_prompt().format(query='q', context='evidence'))
        self.assertIn('自定义函数/Callable 处理器的返回文本不能称为默认错误模板', rendered)
        self.assertIn('不能把一个片段的默认开关与另一段配置不明的输出拼接成默认流程', rendered)


if __name__ == '__main__':
    unittest.main(verbosity=2)
