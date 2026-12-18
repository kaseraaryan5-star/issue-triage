"""Entry point.  Run with:

    uvicorn issuetriage.main:build_app --factory --port 8000

Environment variables:
    WEBHOOK_SECRET  required, the secret you set on the GitHub webhook
    GITHUB_TOKEN    required unless DRY_RUN=1
    DRY_RUN         "1" logs labels/comments instead of posting them
    DB_PATH         default ./issuetriage.db
    MODEL_PATH      default ./model.joblib (create it with: python -m issuetriage.train)
"""
from __future__ import annotations

import logging
import os

from .app import create_app
from .classifier import TfidfClassifier
from .duplicates import DuplicateFinder
from .github import DryRunClient, GitHubClient
from .store import Store


def build_app():
    logging.basicConfig(level=logging.INFO)
    secret = os.environ.get("WEBHOOK_SECRET", "")
    dry_run = os.environ.get("DRY_RUN") == "1"
    token = os.environ.get("GITHUB_TOKEN", "")
    if not dry_run and not token:
        raise SystemExit("GITHUB_TOKEN is required (or set DRY_RUN=1)")
    client = DryRunClient() if dry_run else GitHubClient(token)
    return create_app(
        secret=secret,
        store=Store(os.environ.get("DB_PATH", "issuetriage.db")),
        classifier=TfidfClassifier.load(os.environ.get("MODEL_PATH", "model.joblib")),
        finder=DuplicateFinder(),
        client=client,
    )
