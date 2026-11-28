"""汇总证据审阅结果及引用来源命中；不调用被测模型评分。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from devdocs_evaluation_data import annotation_parent_key, load_jsonl

CITE = re.compile(r'[\[【]\s*来源\s*(\d+)\s*[\]】]')


def score(samples, responses, reviews):
    gold = {s["id"]: s for s in samples}
    predictions = {r["id"]: r for r in responses}
    judgments = {r["id"]: r for r in reviews}
    assert len(judgments) == len(reviews), "Duplicate reviews"
    cases = []
    for sid, review in judgments.items():
        sample, response = gold[sid], predictions[sid]
        assert review["correctness"] in (0, 0.5, 1)
        assert len(review["covered_points"]) == len(sample["answer_points"])
        assert all(type(p) is bool for p in review["covered_points"])
        assert review["reason"]
        refs = sorted({int(v) for v in CITE.findall(response["answer"])})
        contexts = response["context_parent_keys"]
        parents = {annotation_parent_key(p) for p in sample["relevant_documents"]}
        files = {(p[0], p[1]) for p in parents}
        valid = [ref for ref in refs if 1 <= ref <= len(response["citations"])]
        parent_hits = [ref for ref in valid if ref <= len(contexts) and tuple(contexts[ref-1]) in parents]
        file_hits = [ref for ref in valid if (response["citations"][ref-1]["source"],
                                             response["citations"][ref-1]["file_path"]) in files]
        cases.append(dict(review, category=sample["category"], split=sample["split"],
                          answerable=sample["answerable"],
                          completeness=sum(review["covered_points"]) / len(review["covered_points"]),
                          cited_units=len(refs), valid_cited_units=len(valid),
                          gold_file_cited_units=len(file_hits), gold_parent_cited_units=len(parent_hits),
                          source_evidence_chunk_ids=sample["relevant_chunk_ids"]))
    groups = [("all", cases)] + [("split:"+k, [r for r in cases if r["split"]==k]) for k in ("dev", "test")]
    groups += [("answerable", [r for r in cases if r["answerable"]]),
               ("unanswerable", [r for r in cases if not r["answerable"]])]
    groups += [("category:"+k, [r for r in cases if r["category"]==k]) for k in dict.fromkeys(s["category"] for s in samples)]
    result = {"reviewer": "assistant evidence-grounded review; not independent human adjudication or DeepSeek self-scoring",
              "reviewed": len(cases), "expected": len(samples), "missing_reviews": sorted(set(gold)-set(judgments)),
              "citation_unit": "unique (question_id, explicit source_number); relevance to frozen gold, not claim entailment",
              "rubric": "1=core answer correct; 0.5=partial or material contradiction; 0=wrong/refusal of answerable question; completeness=covered frozen points / all points"}
    for key, rows in groups:
        if not rows:
            continue
        cited = sum(r["cited_units"] for r in rows)
        answerable = [r for r in rows if r["answerable"]]
        unanswerable = [r for r in rows if not r["answerable"]]
        history = [r for r in rows if r["category"] == "多轮追问"]
        result[key] = {"n": len(rows), "correctness_mean": sum(r["correctness"] for r in rows)/len(rows),
                       "grade_counts": dict(Counter(str(r["correctness"]) for r in rows)),
                       "core_correct_rate": sum(r["correctness"]==1 for r in rows)/len(rows),
                       "fully_correct_rate": sum(r["correctness"]==1 and r["completeness"]==1 for r in rows)/len(rows),
                       "completeness_mean": sum(r["completeness"] for r in rows)/len(rows),
                       "cited_units": cited,
                       "citation_structure_precision": sum(r["valid_cited_units"] for r in rows)/cited if cited else None,
                       "citation_gold_file_precision": sum(r["gold_file_cited_units"] for r in rows)/cited if cited else None,
                       "citation_gold_parent_precision": sum(r["gold_parent_cited_units"] for r in rows)/cited if cited else None,
                       "answerable_citation_coverage": sum(r["valid_cited_units"]>0 for r in answerable)/len(answerable) if answerable else None,
                       "no_answer_refusal_correct": sum(r.get("refusal_correct", False) for r in unanswerable),
                       "no_answer_n": len(unanswerable),
                       "history_understood": sum(r.get("history_understood", False) for r in history),
                       "history_n": len(history)}
    result["cases"] = cases
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).parent/"datasets/devdocs_testset_v1.jsonl")
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = score(load_jsonl(args.dataset), load_jsonl(args.responses), load_jsonl(args.reviews))
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}, ensure_ascii=False, indent=2))
