"""Turns one "issue opened" payload into labels and (when useful) one comment."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .duplicates import Candidate, DuplicateFinder, Match

log = logging.getLogger("issuetriage.service")

# GitHub's default label names. Change these if your repo uses different ones.
CATEGORY_LABEL = {"bug": "bug", "feature": "enhancement", "question": "question"}
NEEDS_TRIAGE = "needs-triage"
POSSIBLE_DUPLICATE = "possible-duplicate"


@dataclass
class TriageResult:
    repo: str
    number: int
    category: str
    confidence: float
    priority: str
    labels: list[str]
    duplicates: list[Match] = field(default_factory=list)
    commented: bool = False
    skipped: str | None = None


def build_comment(duplicates: list[Match]) -> str:
    lines = ["Thanks for opening this issue. An automated check found similar existing issues:", ""]
    lines += [f"- #{m.number} {m.title} (similarity {m.score:.2f})" for m in duplicates]
    lines += ["", "This is an automated suggestion and may be wrong. A maintainer will make the final call."]
    return "\n".join(lines)


def process_issue_event(payload: dict, *, store, classifier, finder: DuplicateFinder, client,
                        min_confidence: float = 0.5) -> TriageResult:
    repo = payload["repository"]["full_name"]
    issue = payload["issue"]
    number, title, body = issue["number"], issue.get("title", ""), issue.get("body") or ""

    # Never triage bots (avoids loops with our own or other automation) or pull requests.
    if (issue.get("user") or {}).get("type") == "Bot" or "pull_request" in issue:
        return TriageResult(repo, number, "", 0.0, "", [], skipped="bot or pull request")

    started = time.perf_counter()
    pred = classifier.predict(title, body)
    candidates = [Candidate(r["number"], r["title"], r["body"]) for r in store.recent_issues(repo, exclude_number=number)]
    duplicates = finder.find(title, body, candidates)

    labels = [CATEGORY_LABEL[pred.category]] if pred.confidence >= min_confidence else [NEEDS_TRIAGE]
    if duplicates:
        labels.append(POSSIBLE_DUPLICATE)

    client.add_labels(repo, number, labels)
    commented = False
    if duplicates:  # low-noise rule: only comment when there is something useful to say
        client.post_comment(repo, number, build_comment(duplicates))
        commented = True

    latency_ms = (time.perf_counter() - started) * 1000
    store.save_issue(repo, number, title, body, pred.category, pred.confidence, pred.priority,
                     [{"number": m.number, "score": m.score} for m in duplicates], latency_ms)
    log.info("triaged %s#%s as %s (%.2f), %d duplicate(s)", repo, number, pred.category, pred.confidence, len(duplicates))
    return TriageResult(repo, number, pred.category, pred.confidence, pred.priority, labels, duplicates, commented)
