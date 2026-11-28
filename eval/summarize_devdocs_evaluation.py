"""从不可变真实运行输出离线重算多粒度指标，明确最终父块的 Top-2 深度。"""
import argparse
import hashlib
import json
from pathlib import Path

from devdocs_evaluation_data import load_jsonl
from run_devdocs_evaluation import recompute_metrics, summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = recompute_metrics(load_jsonl(args.dataset), load_jsonl(args.responses), final_k=2)
    result = {"responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
              "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
              "summary": summarize(rows), "records": rows}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps(result["summary"]["all"], ensure_ascii=False, indent=2))
