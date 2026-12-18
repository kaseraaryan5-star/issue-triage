"""Evaluation:  python -m issuetriage.evaluate --data data/issues_sample.jsonl

Classification: 5-fold stratified cross-validation, so every issue is predicted by a model
that never saw it. Duplicates: each issue is compared only against EARLIER issues, like
a real repo; we sweep the similarity threshold and report precision/recall.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .classifier import LABELS, build_pipeline, issue_text
from .duplicates import Candidate, DuplicateFinder
from .train import load_jsonl


def eval_classification(rows: list[dict], seed: int = 42) -> dict:
    texts = [issue_text(r["title"], r["body"]) for r in rows]
    y = np.array([r["label"] for r in rows])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pipe = build_pipeline()
    probs = cross_val_predict(pipe, texts, y, cv=cv, method="predict_proba")
    classes = np.array(sorted(set(y)))
    pred = classes[probs.argmax(axis=1)]
    conf = probs.max(axis=1)
    report = classification_report(y, pred, labels=list(LABELS), output_dict=True, zero_division=0)
    sweep = []
    for t in (0.4, 0.5, 0.6, 0.7):
        m = conf >= t
        sweep.append({
            "min_confidence": t,
            "coverage": float(m.mean()),
            "accuracy": float((pred[m] == y[m]).mean()) if m.any() else None,
        })
    return {
        "n": len(rows),
        "report": report,
        "confusion": confusion_matrix(y, pred, labels=list(LABELS)).tolist(),
        "confidence_sweep": sweep,
    }


def eval_duplicates(rows: list[dict], thresholds=(0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)) -> dict:
    rows = sorted(rows, key=lambda r: r["id"])
    positives = [r for r in rows if r["dup_of"] is not None]
    out = []
    for thr in thresholds:
        finder = DuplicateFinder(threshold=thr, top_k=1)
        flagged = tp = 0
        for i, r in enumerate(rows):
            earlier = [Candidate(c["id"], c["title"], c["body"]) for c in rows[:i]]
            matches = finder.find(r["title"], r["body"], earlier)
            if matches:
                flagged += 1
                if r["dup_of"] is not None and matches[0].number == r["dup_of"]:
                    tp += 1
        out.append({
            "threshold": thr, "flagged": flagged, "correct": tp,
            "precision": tp / flagged if flagged else None,
            "recall": tp / len(positives) if positives else None,
        })
    return {"n_issues": len(rows), "n_true_duplicates": len(positives), "sweep": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    rows = load_jsonl(args.data)

    cls = eval_classification(rows)
    print(f"== Classification (5-fold CV, N={cls['n']}) ==")
    print(f"{'class':10s} {'precision':>9s} {'recall':>7s} {'f1':>6s} {'support':>8s}")
    for lab in LABELS:
        m = cls["report"][lab]
        print(f"{lab:10s} {m['precision']:9.2f} {m['recall']:7.2f} {m['f1-score']:6.2f} {int(m['support']):8d}")
    print(f"macro F1 = {cls['report']['macro avg']['f1-score']:.2f}, accuracy = {cls['report']['accuracy']:.2f}")
    print(f"confusion (rows=true, cols=pred, order={list(LABELS)}): {cls['confusion']}")
    print("min_confidence -> share of issues auto-labelled, accuracy on those (the rest get needs-triage):")
    for s in cls["confidence_sweep"]:
        acc = "-" if s["accuracy"] is None else f"{s['accuracy']:.2f}"
        print(f"  >= {s['min_confidence']:.1f}: {s['coverage']:4.0%} labelled, accuracy {acc}")

    dup = eval_duplicates(rows)
    print(f"\n== Duplicates (N={dup['n_issues']}, true duplicates={dup['n_true_duplicates']}) ==")
    print(f"{'threshold':>9s} {'flagged':>8s} {'correct':>8s} {'precision':>9s} {'recall':>7s}")
    for s in dup["sweep"]:
        p = "-" if s["precision"] is None else f"{s['precision']:.2f}"
        r = "-" if s["recall"] is None else f"{s['recall']:.2f}"
        print(f"{s['threshold']:9.2f} {s['flagged']:8d} {s['correct']:8d} {p:>9s} {r:>7s}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"classification": cls, "duplicates": dup}, f, indent=2)


if __name__ == "__main__":
    main()
