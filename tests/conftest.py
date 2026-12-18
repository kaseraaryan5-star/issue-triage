import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from issuetriage.app import create_app
from issuetriage.classifier import Prediction, TfidfClassifier
from issuetriage.duplicates import DuplicateFinder
from issuetriage.store import Store
from issuetriage.train import load_jsonl

DATA = Path(__file__).resolve().parent.parent / "data" / "issues_sample.jsonl"
SECRET = "test-secret"


class FakeClient:
    """Stands in for GitHub: records calls, can fail the first N times."""

    def __init__(self, fail_times: int = 0):
        self.labels, self.comments, self.fail_times = [], [], fail_times

    def add_labels(self, repo, number, labels):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("github is down")
        self.labels.append((repo, number, labels))

    def post_comment(self, repo, number, body):
        self.comments.append((repo, number, body))


class FixedClassifier:
    def __init__(self, category="bug", confidence=0.9):
        self.pred = Prediction(category=category, confidence=confidence, priority="medium")

    def predict(self, title, body):
        return self.pred


def sign(raw: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()


def issue_payload(number=101, title="Something broke", body="It fails.", action="opened",
                  user_type="User", repo="acme/widgets") -> dict:
    return {
        "action": action,
        "issue": {"number": number, "title": title, "body": body, "user": {"login": "u", "type": user_type}},
        "repository": {"full_name": repo},
    }


def post_webhook(http, payload, *, event="issues", delivery="delivery-1", secret=SECRET, raw=None, signature=None):
    raw = raw if raw is not None else json.dumps(payload).encode()
    headers = {"X-GitHub-Event": event, "Content-Type": "application/json",
               "X-Hub-Signature-256": signature if signature is not None else sign(raw, secret)}
    if delivery:
        headers["X-GitHub-Delivery"] = delivery
    return http.post("/webhook", content=raw, headers=headers)


@pytest.fixture(scope="session")
def trained():
    rows = load_jsonl(str(DATA))
    return TfidfClassifier().fit([r["title"] for r in rows], [r["body"] for r in rows], [r["label"] for r in rows])


@pytest.fixture
def env(trained):
    store, client = Store(), FakeClient()
    app = create_app(secret=SECRET, store=store, classifier=trained, finder=DuplicateFinder(), client=client)
    return SimpleNamespace(http=TestClient(app), store=store, client=client, app_factory=lambda **kw: create_app(
        secret=SECRET, store=kw.get("store", store), classifier=kw.get("classifier", trained),
        finder=DuplicateFinder(), client=kw.get("client", client)))
