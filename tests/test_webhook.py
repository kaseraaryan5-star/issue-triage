import pytest
from fastapi.testclient import TestClient

from issuetriage.app import create_app, verify_signature
from issuetriage.duplicates import DuplicateFinder
from issuetriage.store import Store

from conftest import SECRET, FakeClient, FixedClassifier, issue_payload, post_webhook, sign


def test_health(env):
    assert env.http.get("/health").json() == {"status": "ok"}


def test_empty_secret_refuses_to_start(trained):
    with pytest.raises(ValueError):
        create_app(secret="", store=Store(), classifier=trained, finder=DuplicateFinder(), client=FakeClient())


def test_verify_signature_unit():
    raw = b'{"a": 1}'
    assert verify_signature(SECRET, raw, sign(raw))
    assert not verify_signature(SECRET, raw, sign(raw, "other"))
    assert not verify_signature(SECRET, raw, None)
    assert not verify_signature(SECRET, raw, "sha1=abc")
    assert not verify_signature(SECRET, raw + b" ", sign(raw))  # body changed after signing


def test_rejects_missing_signature(env):
    r = post_webhook(env.http, issue_payload(), signature="")
    assert r.status_code == 401
    assert env.client.labels == []


def test_rejects_wrong_signature_and_does_not_claim_delivery(env):
    r = post_webhook(env.http, issue_payload(), secret="wrong-secret")
    assert r.status_code == 401
    assert env.store.delivery_status("delivery-1") is None  # nothing recorded for a forged request


def test_valid_issue_is_accepted_and_labelled(env):
    r = post_webhook(env.http, issue_payload(title="App crashes on startup with a traceback",
                                             body="Exits immediately with KeyError after upgrading."))
    assert r.status_code == 202 and r.json() == {"status": "accepted"}
    assert len(env.client.labels) == 1
    repo, number, labels = env.client.labels[0]
    assert (repo, number) == ("acme/widgets", 101)
    assert env.store.delivery_status("delivery-1") == "done"
    assert env.store.get_issue("acme/widgets", 101)["latency_ms"] is not None


def test_same_delivery_twice_is_processed_once(env):
    first = post_webhook(env.http, issue_payload(), delivery="same-id")
    second = post_webhook(env.http, issue_payload(), delivery="same-id")
    assert first.status_code == 202
    assert second.json() == {"status": "duplicate"}
    assert len(env.client.labels) == 1


def test_missing_delivery_header_is_400(env):
    assert post_webhook(env.http, issue_payload(), delivery=None).status_code == 400


def test_ping_event(env):
    assert post_webhook(env.http, {"zen": "hi"}, event="ping").json() == {"status": "pong"}


@pytest.mark.parametrize("event,action", [("issues", "edited"), ("issues", "closed"), ("push", "opened")])
def test_other_events_are_ignored(env, event, action):
    r = post_webhook(env.http, issue_payload(action=action), event=event)
    assert r.json() == {"status": "ignored"}
    assert env.client.labels == []


def test_invalid_json_with_valid_signature_is_400(env):
    assert post_webhook(env.http, None, raw=b"not json").status_code == 400


def test_oversized_payload_is_413(env):
    assert post_webhook(env.http, None, raw=b"x" * 1_000_001).status_code == 413


def test_bot_authored_issue_is_skipped(env):
    r = post_webhook(env.http, issue_payload(user_type="Bot"))
    assert r.status_code == 202
    assert env.client.labels == []
    assert env.store.delivery_status("delivery-1") == "done"


def test_failed_delivery_can_be_redelivered(trained):
    store, client = Store(), FakeClient(fail_times=1)
    http = TestClient(create_app(secret=SECRET, store=store, classifier=trained,
                                 finder=DuplicateFinder(), client=client))
    assert post_webhook(http, issue_payload(), delivery="retry-me").status_code == 202
    assert store.delivery_status("retry-me") == "error"
    assert client.labels == []
    # GitHub's "redeliver" sends the same delivery id again
    assert post_webhook(http, issue_payload(), delivery="retry-me").status_code == 202
    assert store.delivery_status("retry-me") == "done"
    assert len(client.labels) == 1


def test_low_confidence_gets_needs_triage_label():
    store, client = Store(), FakeClient()
    http = TestClient(create_app(secret=SECRET, store=store, classifier=FixedClassifier(confidence=0.2),
                                 finder=DuplicateFinder(), client=client))
    post_webhook(http, issue_payload())
    assert client.labels[0][2] == ["needs-triage"]
