"""只重算本轮在线记录，不调用模型，不读取v1旧答案，不修改冻结v2标签。"""
import sys,pathlib,json,hashlib,re,math,itertools,statistics,argparse
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'eval'))
from devdocs_evaluation_data import load_jsonl,load_catalog,parent_key,latency_stats
from devdocs_v2_metrics import score_retrieval,supported,evidence_parent,summarize_v2
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir',type=pathlib.Path,required=True)
args=parser.parse_args()
RUN=args.run_dir
samples=load_jsonl(ROOT/'eval/datasets/devdocs_testset_v2.jsonl');gold={s['id']:s for s in samples}
rows=load_jsonl(RUN/'responses.jsonl');reviews=json.loads((RUN/'manual_review_decisions.json').read_text(encoding='utf8'))
manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf8'))
assert hashlib.sha256((ROOT/'eval/datasets/devdocs_testset_v2.jsonl').read_bytes()).hexdigest()==manifest['dataset_sha256']
assert len(rows)==manifest['completed_cases']
assert [r['id'] for r in rows]==[s['id'] for s in samples[:len(rows)]]
assert all(r[k]==gold[r['id']][k] for r in rows for k in ('question','split','category'))
# 直接用本轮真实两路融合记录保存的实体，避免依赖旧语料或临时目录。
catalog={t['id']:t for r in rows for t in r['uniform_top10']}
for r in rows:
    for branch in r['hybrid_lists']:
        for hit in branch: catalog[hit['id']]=dict(hit['entity'],id=hit['id'])
def mean(xs): return statistics.mean(xs) if xs else None
def ndcg(ids,grades):
    seen=set();dcg=0
    for i,cid in enumerate(ids[:10]):
        if cid not in seen: dcg+=(2**grades.get(cid,0)-1)/math.log2(i+2)
        seen.add(cid)
    ideal=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(sorted(grades.values(),reverse=True)[:10]))
    return dcg/ideal if ideal else None
judgments=[]
for row in rows:
    s=gold[row['id']];ev={e['child_chunk_id']:e for e in s['evidence']};required={p['point_id'] for p in s['required_points']}
    eligible=s['answerable'] and s['answerability_review']['status']=='sufficient'
    grades={cid:2 if supported(e,'child')>=required else 1 for cid,e in ev.items() if supported(e,'child') & required}
    ids=[r['id'] for r in row['uniform_top10'][:10]]
    unknown=list(dict.fromkeys(cid for cid in ids if cid not in ev or ev[cid]['child_judgment_status']=='unknown'))
    knownparents={};possibleparents={}
    for e in ev.values():
        key=evidence_parent(e)
        knownparents.setdefault(key,set()).update(supported(e,'parent') & required)
        possibleparents.setdefault(key,set()).update((supported(e,'parent') | set(e['parent_unconfirmed_points'])) & required)
    keylist=[tuple(k) for k in row['context_parent_keys']]
    promptcalls=[c for c in row['api_calls'] if c['phase']=='generation']
    assert len(promptcalls)==1,(row['id'],len(promptcalls))
    prompt=promptcalls[0]['input_messages'][-1]['content']
    context=prompt.split('**上下文**:',1)[1].split('**对话历史**:',1)[0]
    for key in keylist:
        real=next(r for r in catalog.values() if parent_key(r)==key)
        assert real['parent_content'] in context,('Effective parent not in actual final prompt',row['id'],key)
    known=set().union(*(knownparents.get(k,set()) for k in keylist)) & required
    possible=set().union(*(possibleparents.get(k,required) for k in keylist)) & required
    r=dict(id=row['id'],split=s['split'],question=s['question'],category=s['category'],eligible=eligible,
           direct=score_retrieval(s,row)['direct_confirmed_pool'],unknown_ranks=[i+1 for i,cid in enumerate(ids) if cid in unknown],
           prompt_covered_points=sorted(known),prompt_coverage_interval=[len(known)/len(required),len(possible)/len(required)] if eligible else [None,None],
           response_ms=row['response_ms'],answer_sha256=hashlib.sha256(row['answer'].encode()).hexdigest(),
           generation_complete=row['generation_complete'])
    review=reviews.get(s['id'][-3:])
    prompt_review=(review or {}).get('prompt_review')
    if prompt_review:
        assert prompt_review['context_sha256']==hashlib.sha256(context.encode()).hexdigest()
        assert set(prompt_review['decisions'])==required
        for quote in prompt_review['quotes']: assert quote in context
        r['prompt_run_review']=prompt_review
        r['prompt_coverage_final']=sum(prompt_review['decisions'].values())/len(required) if eligible else None
    else:
        r['prompt_coverage_final']=r['prompt_coverage_interval'][0] if r['prompt_coverage_interval'][0]==r['prompt_coverage_interval'][1] else None
    if eligible and grades:
        h=len(set(ids[:5])&grades.keys());a=len(set(ids[:5])&set(unknown));b=len(set(unknown)-set(ids[:5]))
        r['direct_recall_sensitivity']=[h/(len(grades)+b),(h+a)/(len(grades)+a)]
        first=next((i+1 for i,cid in enumerate(ids) if cid in grades),None)
        firstpossible=next((i+1 for i,cid in enumerate(ids) if cid in grades or cid in unknown),None)
        r['mrr_interval']=[1/first if first else 0,1/firstpossible if firstpossible else 0]
        values=[]
        for choices in itertools.product(range(3),repeat=len(unknown)):
            g=dict(grades);g.update((cid,v) for cid,v in zip(unknown,choices) if v)
            values.append(ndcg(ids,g))
        r['ndcg_sensitivity']=[min(values),max(values)]
    for k in [5,10]:
        keys=[parent_key(t) for t in row['uniform_top10'][:k]]
        lo=any(knownparents.get(key,set()) for key in keys)
        hi=any(possibleparents.get(key,required) for key in keys)
        r[f'parent_hit_{k}_interval']=[int(lo),int(hi)] if eligible else [None,None]
    if review:
        assert review['answer_sha256']==hashlib.sha256(row['answer'].encode()).hexdigest(), 'Review belongs to a different answer'
        bits=[{'1':True,'0':False,'?':None}[c] for c in review['points']]
        assert len(bits)==len(s['required_points']),(s['id'],bits)
        r['point_decisions']=[dict(point_id=p['point_id'],criterion=p['criterion'],correct=v) for p,v in zip(s['required_points'],bits)]
        r['core_correct']=review.get('core',all(bits) if None not in bits else None)
        r['answer_completeness']=sum(v is True for v in bits)/len(bits) if None not in bits else None
        r['review_note']=review['note']
    else: r.update(core_correct=None,answer_completeness=None,review_note='unreviewed')
    # 仅编号合法率，不把编号有效冒充语义引用准确性。
    without_code=re.sub(r'```.*?```','',row['answer'],flags=re.S)
    without_code=re.sub(r'`[^`]*`','',without_code)
    cites=sorted(set(map(int,re.findall(r'\[(?:来源\s*)?(\d+)\]',without_code))))
    r['citation_indices']=cites;r['valid_citation_indices']=[i for i in cites if 1<=i<=len(row['citations'])]
    r['required_claim_citation_pairs']=[]
    if review and review.get('cites'):
        assert len(review['cites'])==len(s['required_points'])
        for p,index in zip(s['required_points'],map(int,review['cites'])):
            if not index: continue
            assert index in r['valid_citation_indices'],(s['id'],index)
            key=keylist[index-1]
            entailed=True if p['point_id'] in knownparents.get(key,set()) else None
            if prompt_review and p['point_id'] in prompt_review.get('source_support',{}).get(str(index),[]):
                entailed=True
            unsupported=(review.get('unsupported_citation_claims') or {}).get(p['point_id'])
            if unsupported: entailed=False
            r['required_claim_citation_pairs'].append(dict(point_id=p['point_id'],source_index=index,
                source=row['citations'][index-1],parent_key=key,entailed=entailed,
                unsupported_reason=unsupported,
                method='reviewer-linked required claim to explicit source number in fresh answer; support verified against frozen evidence for actual prompt parent; absent support stays unknown'))
    judgments.append(r)
summary={}
for scope in ['all','dev','test']:
    rr=[r for r in judgments if scope=='all' or r['split']==scope]
    dd=[r for r in rr if r['direct']['recall_at_5'] is not None];pp=[r for r in rr if r['eligible']]
    complete=[r['answer_completeness'] for r in rr if r['answer_completeness'] is not None]
    pairs=[p for r in rr for p in r['required_claim_citation_pairs']]
    knownpairs=[p for p in pairs if p['entailed'] is not None]
    summary[scope]=dict(n=len(rr),direct_n=len(dd),parent_prompt_n=len(pp),
        direct={k:mean([r['direct'][k] for r in dd]) for k in ['recall_at_5','mrr_at_10','ndcg_at_10']},
        direct_unknown_questions=sum(bool(r['unknown_ranks']) for r in dd),
        direct_closed_n=sum(not r['unknown_ranks'] for r in dd),
        recall_sensitivity=[mean([r['direct_recall_sensitivity'][i] for r in dd]) for i in [0,1]],
        mrr_interval=[mean([r['mrr_interval'][i] for r in dd]) for i in [0,1]],
        ndcg_sensitivity=[mean([r['ndcg_sensitivity'][i] for r in dd]) for i in [0,1]],
        parent_hit={str(k):[mean([r[f'parent_hit_{k}_interval'][i] for r in pp]) for i in [0,1]] for k in [5,10]},
        prompt_coverage_interval=[mean([r['prompt_coverage_interval'][i] for r in pp]) for i in [0,1]],
        prompt_coverage_final=mean([r['prompt_coverage_final'] for r in pp if r['prompt_coverage_final'] is not None]),
        prompt_coverage_final_known_n=sum(r['prompt_coverage_final'] is not None for r in pp),
        prompt_final_fully_covered=sum(r['prompt_coverage_final']==1 for r in pp),
        prompt_fully_covered=sum(r['prompt_coverage_interval'][0]==1 for r in pp),
        core_pass=sum(r['core_correct'] is True for r in rr),core_fail=sum(r['core_correct'] is False for r in rr),
        core_unknown=sum(r['core_correct'] is None for r in rr),completeness_known_n=len(complete),completeness_mean=mean(complete),
        response=latency_stats([r['response_ms'] for r in rr]),
        explicit_citation_units=sum(len(r['citation_indices']) for r in rr),valid_citation_units=sum(len(r['valid_citation_indices']) for r in rr),
        required_claim_citation_pairs=len(pairs),required_claim_citation_known=len(knownpairs),
        required_claim_citation_supported=sum(p['entailed'] is True for p in knownpairs),
        required_claim_citation_accuracy=mean([int(p['entailed']) for p in knownpairs]))
result={'scope':'Fresh online rows only; frozen v2 qrels; source-based assistant core review, not independent adjudication; whole-answer citation entailment not certified',
        'dataset_sha256':manifest['dataset_sha256'],'responses_sha256':hashlib.sha256((RUN/'responses.jsonl').read_bytes()).hexdigest(),
        'splits':summary,'per_record':judgments,'execution':summarize_v2(rows)}
(RUN/'v2_online_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
(RUN/'answer_reviews.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in judgments),encoding='utf8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
