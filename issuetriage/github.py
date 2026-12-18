"""Minimal GitHub REST client (labels + comments)."""
from __future__ import annotations

import logging

import httpx

log = logging.getLogger("issuetriage.github")


class GitHubClient:
    def __init__(self, token: str, base_url: str = "https://api.github.com",
                 transport: httpx.BaseTransport | None = None, timeout: float = 10.0):
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "issuetriage",
            },
        )

    def add_labels(self, repo: str, number: int, labels: list[str]) -> None:
        r = self._http.post(f"/repos/{repo}/issues/{number}/labels", json={"labels": labels})
        r.raise_for_status()

    def post_comment(self, repo: str, number: int, body: str) -> None:
        r = self._http.post(f"/repos/{repo}/issues/{number}/comments", json={"body": body})
        r.raise_for_status()


class DryRunClient:
    """Logs what would be posted. Use while testing against a real webhook."""

    def add_labels(self, repo: str, number: int, labels: list[str]) -> None:
        log.info("DRY RUN: %s#%s labels=%s", repo, number, labels)

    def post_comment(self, repo: str, number: int, body: str) -> None:
        log.info("DRY RUN: %s#%s comment=%r", repo, number, body)
