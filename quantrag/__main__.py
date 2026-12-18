import argparse
import json

from quantrag.ingest import build

p = argparse.ArgumentParser(prog="quantrag")
sub = p.add_subparsers(dest="cmd", required=True)
sub.add_parser("ingest").add_argument("arxiv_id")
r = sub.add_parser("run")
r.add_argument("arxiv_id")
r.add_argument("--target", required=True)
r.add_argument("--max-iters", type=int, default=4)
a = p.parse_args()

if a.cmd == "ingest":
    print(json.dumps(build(a.arxiv_id), indent=1))
else:
    from quantrag.pipeline import run

    report, out = run(a.arxiv_id, a.target, a.max_iters)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=1))
    print(f"artifacts: {out}")
