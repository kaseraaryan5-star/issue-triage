import json

import httpx
import pytest

from issuetriage.duplicates import Candidate, DuplicateFinder
from issuetriage.fetch import fetch_issues, parse_map, to_rows
from issuetriage.github import GitHubClient
from issuetriage.store import Store


# ---- duplicates ----

CANDS = [
    Candidate(1, "CSV export drops the last row", "Exporting 100 rows gives 99 rows"),
    Candidate(2, "Login returns 500 for unicode passwords", "Emoji in password gives Internal Server Error"),
]


def test_finds_the_right_duplicate_first():
    m = DuplicateFinder(threshold=0.2).find("Unicode password causes 500 on login", "emoji breaks login", CANDS)
    assert m and m[0].number == 2


def test_no_candidates_gives_no_matches():
    assert DuplicateFinder().find("a title", "a body", []) == []


def test_high_threshold_filters_everything():
    assert DuplicateFinder(threshold=0.99).find("Unicode password causes 500 on login", "", CANDS) == []


def test_text_made_only_of_stop_words_does_not_crash():
    assert DuplicateFinder().find("the and of", "to a in", [Candidate(1, "the", "and")]) == []


# ---- store ----

def test_claim_delivery_semantics():
    s = Store()
    assert s.claim_delivery("d1") is True
    assert s.claim_delivery("d1") is False          # still processing
    s.finish_delivery("d1")
    assert s.claim_delivery("d1") is False          # done
    assert s.claim_delivery("d2") is True
    s.finish_delivery("d2", error="boom")
    assert s.delivery_status("d2") == "error"
    assert s.claim_delivery("d2") is True           # failed deliveries may be retried
    assert s.delivery_status("d2") == "processing"


def test_recent_issues_excludes_given_number_and_other_repos():
    s = Store()
    s.save_issue("a/b", 1, "t1", "b1", "bug", 0.9, "low", [], 1)
    s.save_issue("a/b", 2, "t2", "b2", "bug", 0.9, "low", [], 1)
    s.save_issue("c/d", 3, "t3", "b3", "bug", 0.9, "low", [], 1)
    assert [r["number"] for r in s.recent_issues("a/b", exclude_number=2)] == [1]


def test_sql_injection_text_is_stored_as_data():
    s = Store()
    s.save_issue("a/b", 1, "x'); DROP TABLE issues;--", "b", "bug", 0.9, "low", [], 1)
    assert s.get_issue("a/b", 1)["title"] == "x'); DROP TABLE issues;--"


# ---- GitHub client (no network: httpx.MockTransport) ----

def test_github_client_sends_label_and_comment_requests():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(200, json=[])

    c = GitHubClient("tok", transport=httpx.MockTransport(handler))
    c.add_labels("acme/widgets", 5, ["bug"])
    c.post_comment("acme/widgets", 5, "hello")
    assert seen[0] == ("POST", "/repos/acme/widgets/issues/5/labels", "Bearer tok", {"labels": ["bug"]})
    assert seen[1] == ("POST", "/repos/acme/widgets/issues/5/comments", "Bearer tok", {"body": "hello"})


@pytest.mark.parametrize("status", [403, 404, 500])
def test_github_errors_raise(status):
    c = GitHubClient("tok", transport=httpx.MockTransport(lambda r: httpx.Response(status, json={})))
    with pytest.raises(httpx.HTTPStatusError):
        c.add_labels("a/b", 1, ["bug"])


# ---- dataset fetch/parse (no network) ----

def item(number, labels, body="b", pr=False):
    d = {"number": number, "title": f"t{number}", "body": body, "labels": [{"name": n} for n in labels]}
    if pr:
        d["pull_request"] = {}
    return d


def test_to_rows_keeps_only_unambiguous_labelled_issues():
    rows = to_rows([
        item(1, ["Bug"]), item(2, ["enhancement"]), item(3, ["Question", "good first issue"]),
        item(4, ["bug", "question"]),     # ambiguous: dropped
        item(5, ["wontfix"]),             # unmapped: dropped
        item(6, ["bug"], pr=True),        # pull request: dropped
        item(7, ["bug"], body=None),
    ])
    assert [(r["id"], r["label"]) for r in rows] == [(1, "bug"), (2, "feature"), (3, "question"), (7, "bug")]
    assert rows[-1]["body"] == ""


def test_fetch_issues_paginates_until_empty():
    def handler(request):
        page = int(request.url.params["page"])
        return httpx.Response(200, json=[item(page, ["bug"])] if page <= 2 else [])

    items = fetch_issues("a/b", pages=5, transport=httpx.MockTransport(handler))
    assert [i["number"] for i in items] == [1, 2]


def test_parse_map():
    assert parse_map("Bug=bug, Usage Question=question") == {"bug": "bug", "usage question": "question"}
