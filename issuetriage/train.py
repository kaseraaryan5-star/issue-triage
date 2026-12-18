"""Train the baseline classifier:  python -m issuetriage.train --data data/issues_sample.jsonl --out model.joblib"""
from __future__ import annotations

import argparse
import json

from .classifier import TfidfClassifier


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()
    rows = load_jsonl(args.data)
    clf = TfidfClassifier().fit([r["title"] for r in rows], [r["body"] for r in rows], [r["label"] for r in rows])
    clf.save(args.out)
    print(f"trained on N={len(rows)} issues, saved to {args.out}")


if __name__ == "__main__":
    main()
