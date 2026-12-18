from conftest import FakeClient, FixedClassifier, issue_payload
from issuetriage.duplicates import DuplicateFinder
from issuetriage.service import process_issue_event
from issuetriage.store import Store


def seed(store, number, title, body):
    store.save_issue("acme/widgets", number, title, body, "bug", 0.9, "medium", [], 1.0)


def run(store, client, payload, classifier=None):
    return process_issue_event(payload, store=store, classifier=classifier or FixedClassifier(),
                               finder=DuplicateFinder(), client=client)


def test_near_identical_issue_gets_duplicate_label_and_comment():
    store, client = Store(), FakeClient()
    seed(store, 7, "Login returns 500 when password contains unicode",
         "Posting a password with an emoji to /login gives Internal Server Error.")
    result = run(store, client, issue_payload(number=8, title="Login returns 500 when the password contains unicode characters",
                                              body="Posting a password with an emoji to /login gives Internal Server Error."))
    assert [m.number for m in result.duplicates] == [7]
    assert client.labels[0][2] == ["bug", "possible-duplicate"]
    assert len(client.comments) == 1 and "#7" in client.comments[0][2]
    assert "may be wrong" in client.comments[0][2]  # the comment must say it is automated


def test_unrelated_issue_gets_label_but_no_comment():
    store, client = Store(), FakeClient()
    seed(store, 7, "CSV export drops the last row", "Exporting 100 rows produces a file with 99 rows.")
    result = run(store, client, issue_payload(number=8, title="Dark mode toggle does nothing on Safari",
                                              body="Clicking the toggle in settings has no effect."))
    assert result.duplicates == []
    assert client.comments == []  # low-noise rule
    assert client.labels[0][2] == ["bug"]


def test_issue_never_matches_itself():
    store, client = Store(), FakeClient()
    seed(store, 8, "Same title", "Same body text about crashes")
    result = run(store, client, issue_payload(number=8, title="Same title", body="Same body text about crashes"))
    assert result.duplicates == []


def test_feature_category_maps_to_enhancement_label():
    store, client = Store(), FakeClient()
    run(store, client, issue_payload(), classifier=FixedClassifier(category="feature"))
    assert client.labels[0][2] == ["enhancement"]


def test_pull_request_payload_is_skipped():
    store, client = Store(), FakeClient()
    payload = issue_payload()
    payload["issue"]["pull_request"] = {"url": "x"}
    result = run(store, client, payload)
    assert result.skipped and client.labels == []


def test_issue_without_body_does_not_crash():
    store, client = Store(), FakeClient()
    result = run(store, client, issue_payload(body=None))
    assert result.category == "bug"
