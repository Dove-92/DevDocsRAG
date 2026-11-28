"""冻结v2标签的在线诊断；unknown保持未裁决，不读旧回答或旧排名。"""
import hashlib
import math
from collections import Counter
from devdocs_evaluation_data import latency_stats, parent_key


def evidence_parent(e):
    return (e['source'], e['file_path'], e['parent_id'], e['parent_content_sha256'])


def supported(e, scope):
    return {s['point_id'] for s in e[scope + '_support'] if s['relation'] == 'entails'}


def validate_v2(samples, catalog):
    assert len({s['id'] for s in samples}) == len(samples)
    for s in samples:
        assert s['split'] in ('dev', 'test') and s['required_points']
        for e in s['evidence']:
            r = catalog[e['child_chunk_id']]
            assert parent_key(r) == evidence_parent(e)
            assert hashlib.sha256(r['text'].encode()).hexdigest() == e['child_content_sha256']
        required = {p['point_id'] for p in s['required_points']}
        direct = {e['child_chunk_id'] for e in s['evidence'] if supported(e, 'child') & required}
        assert direct == set(s['direct_child_chunk_ids'])


def score_retrieval(sample, row):
    required = {p['point_id'] for p in sample['required_points']}
    evidence = {e['child_chunk_id']: e for e in sample['evidence']}
    eligible = sample['answerable'] and sample['answerability_review']['status'] == 'sufficient'
    grades = {cid: 2 if supported(e, 'child') >= required else 1
              for cid, e in evidence.items() if supported(e, 'child') & required}
    top = row['uniform_top10'][:10]
    ranking = [r['id'] for r in top]
    unknown = [i + 1 for i, r in enumerate(top)
               if r['id'] not in evidence or evidence[r['id']]['child_judgment_status'] == 'unknown']
    direct = dict(recall_at_5=None, mrr_at_10=None, ndcg_at_10=None)
    if eligible and grades:
        direct['recall_at_5'] = len(set(ranking[:5]) & grades.keys()) / len(grades)
        first = next((i + 1 for i, cid in enumerate(ranking) if cid in grades), None)
        direct['mrr_at_10'] = 1 / first if first else 0.0
        seen = set()
        dcg = 0
        for i, cid in enumerate(ranking):
            if cid not in seen:
                dcg += (2 ** grades.get(cid, 0) - 1) / math.log2(i + 2)
            seen.add(cid)
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(grades.values(), reverse=True)[:10]))
        direct['ndcg_at_10'] = dcg / idcg
    parent_points = {}
    for e in evidence.values():
        parent_points.setdefault(evidence_parent(e), set()).update(supported(e, 'parent') & required)
    positive_parents = {k for k, points in parent_points.items() if points}
    parent_hits = {f'hit_at_{k}': float(any(parent_key(r) in positive_parents for r in top[:k]))
                   if eligible else None for k in (5, 10)}
    keys = [tuple(k) for k in row['context_parent_keys']]
    covered = set().union(*(parent_points.get(k, set()) for k in keys)) & required
    unknown_contexts = [list(k) for k in keys if k not in parent_points or not parent_points[k]]
    return {'direct_confirmed_pool': direct, 'direct_unjudged_ranks': unknown,
            'parent_entry_confirmed_lower_bound': parent_hits,
            'prompt_confirmed_point_ids': sorted(covered),
            'prompt_required_coverage_lower_bound': len(covered) / len(required) if eligible else None,
            'prompt_unconfirmed_parent_keys': unknown_contexts}


def summarize_v2(records):
    result = {'attempted': len(records), 'completed': sum(r['generation_complete'] for r in records)}
    for scope, rows in [('all', records)] + [('split:' + s, [r for r in records if r['split'] == s]) for s in ('dev', 'test')]:
        metrics = {}
        for stage in ('direct_confirmed_pool', 'parent_entry_confirmed_lower_bound'):
            metrics[stage] = {}
            for key in records[0]['v2_retrieval'][stage] if records else []:
                values = [r['v2_retrieval'][stage][key] for r in rows if r['v2_retrieval'][stage][key] is not None]
                metrics[stage][key] = {'n': len(values), 'mean': sum(values) / len(values) if values else None}
        coverage = [r['v2_retrieval']['prompt_required_coverage_lower_bound'] for r in rows if r['v2_retrieval']['prompt_required_coverage_lower_bound'] is not None]
        calls = [c for r in rows for c in r['api_calls']]
        metrics.update(n=len(rows), response=latency_stats([r['response_ms'] for r in rows]),
                       prompt_coverage_lower_bound={'n':len(coverage),'mean':sum(coverage)/len(coverage) if coverage else None},
                       unjudged_top10_questions=sum(bool(r['v2_retrieval']['direct_unjudged_ranks']) for r in rows),
                       api_calls=len(calls), phases=dict(Counter(c['phase'] for c in calls)),
                       http_requests=sum(c['http_requests'] for c in calls),
                       usage_reported_calls=sum(bool(c.get('usage')) for c in calls),
                       tokens={k:sum((c.get('usage') or {}).get(k,0) or 0 for c in calls) for k in ('prompt_tokens','completion_tokens','total_tokens')},
                       api_errors=[{'id':r['id'],'phase':c['phase'],'error':c.get('error')} for r in rows for c in r['api_calls'] if c.get('error')])
        result[scope] = metrics
    return result


if __name__ == '__main__':
    # 合成ID仅测试指标函数，不进入评测集或正式存储。
    def fixture(cid, points, status='confirmed_support'):
        return dict(child_chunk_id=cid, source='s', file_path='f', parent_id=cid,
                    parent_content_sha256=hashlib.sha256(cid.encode()).hexdigest(),
                    child_judgment_status=status,
                    child_support=[dict(point_id=p, relation='entails') for p in points],
                    parent_support=[dict(point_id=p, relation='entails') for p in points])
    sample = dict(answerable=True, answerability_review={'status':'sufficient'},
                  required_points=[{'point_id':'P1'},{'point_id':'P2'}],
                  evidence=[fixture('a',['P1','P2']),fixture('b',['P1']),fixture('optional',['P3'])])
    top = [dict(id=cid,source='s',file_path='f',parent_id=cid,parent_content=cid)
           for cid in ['unknown','b','b','a','optional']]
    result=score_retrieval(sample,dict(uniform_top10=top,context_parent_keys=[list(parent_key(top[3]))]))
    assert result['direct_confirmed_pool']['recall_at_5']==1
    assert result['direct_confirmed_pool']['mrr_at_10']==0.5
    expected=(1/math.log2(3)+3/math.log2(5))/(3+1/math.log2(3))
    assert abs(result['direct_confirmed_pool']['ndcg_at_10']-expected)<1e-12
    assert result['direct_unjudged_ranks']==[1]
    assert result['prompt_required_coverage_lower_bound']==1
    sample['answerable']=False
    assert score_retrieval(sample,dict(uniform_top10=top,context_parent_keys=[]))['direct_confirmed_pool']['recall_at_5'] is None
    assert latency_stats([1, 2, 3])['p95_ms'] == 3
    print('v2 metric self-checks passed: recall, MRR, graded NDCG, duplicate IDs, optional points, unknown ranks, parent identity, prompt coverage, no-answer, P95')
