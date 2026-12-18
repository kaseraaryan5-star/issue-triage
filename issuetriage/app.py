"""FastAPI webhook receiver.

Flow: verify HMAC signature -> claim delivery id (idempotency) -> acknowledge fast (202)
-> do the slow work (classify, find duplicates, call GitHub) in a background task.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .service import process_issue_event

log = logging.getLogger("issuetriage.app")
MAX_BODY_BYTES = 1_000_000


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    """Check GitHub's X-Hub-Signature-256 header (constant-time comparison)."""
    if not header or not header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header)


def create_app(*, secret: str, store, classifier, finder, client, min_confidence: float = 0.5) -> FastAPI:
    if not secret:
        raise ValueError("WEBHOOK_SECRET must not be empty")
    app = FastAPI(title="IssueTriage")

    def run(delivery_id: str, payload: dict) -> None:
        try:
            process_issue_event(payload, store=store, classifier=classifier, finder=finder,
                                client=client, min_confidence=min_confidence)
            store.finish_delivery(delivery_id)
        except Exception as exc:  # noqa: BLE001 - record any failure so a redelivery can retry
            log.exception("processing failed for delivery %s", delivery_id)
            store.finish_delivery(delivery_id, error=f"{type(exc).__name__}: {exc}"[:300])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/webhook")
    async def webhook(request: Request, background: BackgroundTasks):
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="payload too large")
        if not verify_signature(secret, body, request.headers.get("X-Hub-Signature-256")):
            raise HTTPException(status_code=401, detail="invalid signature")

        event = request.headers.get("X-GitHub-Event", "")
        delivery_id = request.headers.get("X-GitHub-Delivery")
        if not delivery_id:
            raise HTTPException(status_code=400, detail="missing X-GitHub-Delivery")
        if event == "ping":
            return {"status": "pong"}
        try:
            payload = json.loads(body)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid JSON")
        if event != "issues" or payload.get("action") != "opened":
            return {"status": "ignored"}
        if not store.claim_delivery(delivery_id):
            return {"status": "duplicate"}

        background.add_task(run, delivery_id, payload)
        return JSONResponse({"status": "accepted"}, status_code=202)

    return app
