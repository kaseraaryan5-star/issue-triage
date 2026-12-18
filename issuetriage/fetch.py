"""Download real labelled issues from one repo (run this on YOUR machine, with a token):

    GITHUB_TOKEN=ghp_xxx python -m issuetriage.fetch --repo owner/name --pages 5 --out data/real.jsonl

Only issues with exactly one label that maps to bug / feature / question are kept.
Pass --map "Bug=bug,Enhancement=feature,Usage Question=question" if the repo names its labels differently.
The "dup_of" field stays null: duplicates must be labelled by hand before the duplicate eval means anything.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import httpx

DEFAULT_MAP = {
    "bug": "bug",
    "enhancement": "feature",
    "feature": "feature",
    "feature request": "feature",
    "question": "question",
    "usage question": "question",
    "support": "question",
}
MAX_BODY = 4000


def to_rows(items: list[dict], label_map: dict[str, str] | None = None) -> list[dict]:
    label_map = label_map or DEFAULT_MAP
    rows = []
    for it in items:
        if "pull_request" in it:  # the issues API also returns PRs
            continue
        mapped = {label_map[name] for l in it.get("labels", []) if (name := l["name"].lower()) in label_map}
        if len(mapped) != 1:
            continue
        rows.append({
            "id": it["number"],
            "title": it["title"],
            "body": (it.get("body") or "")[:MAX_BODY],
            "label": mapped.pop(),
            "dup_of": None,
        })
    return rows


def fetch_issues(repo: str, token: str | None = None, pages: int = 5, state: str = "all",
                 transport: httpx.BaseTransport | None = None) -> list[dict]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "issuetriage"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    items: list[dict] = []
    with httpx.Client(base_url="https://api.github.com", headers=headers, timeout=20, transport=transport) as http:
        for page in range(1, pages + 1):
            r = http.get(f"/repos/{repo}/issues", params={"state": state, "per_page": 100, "page": page})
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            items.extend(batch)
    return items


def parse_map(text: str | None) -> dict[str, str] | None:
    if not text:
        return None
    pairs = (p.split("=", 1) for p in text.split(",") if "=" in p)
    return {k.strip().lower(): v.strip() for k, v in pairs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="owner/name")
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--map")
    args = ap.parse_args()
    items = fetch_issues(args.repo, os.environ.get("GITHUB_TOKEN"), args.pages)
    rows = to_rows(items, parse_map(args.map))
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = Counter(r["label"] for r in rows)
    print(f"fetched {len(items)} items, kept {len(rows)} labelled issues: {dict(counts)}")
    if rows and min(counts.get(k, 0) for k in ("bug", "feature", "question")) < 30:
        print("warning: fewer than 30 examples in some class; the eval numbers will be noisy")


if __name__ == "__main__":
    main()
