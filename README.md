# IssueTriage

A GitHub webhook service that labels new issues (bug / enhancement / question) and
flags possible duplicates. It only comments when it has something useful to say.

```
GitHub "issue opened" -> POST /webhook
   verify HMAC signature -> claim delivery id (idempotency) -> reply 202 fast
   background: classify -> find duplicates -> add labels (+ comment if duplicates) -> save to SQLite
```

## Status

- Work in progress. Not deployed; it has only been run locally (with `DRY_RUN=1` and signed test requests).
- All evaluation numbers in this README come from 76 hand-written synthetic issues (`data/issues_sample.jsonl`), not from real repositories. Treat them as a pipeline sanity check, not a benchmark.
- The evaluation on real public-repo issues (`python -m issuetriage.fetch`) is the next step. This section will be updated with real numbers and N when it is done.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                                    # 54 tests, ~1 second
python -m issuetriage.evaluate --data data/issues_sample.jsonl
python -m issuetriage.train --data data/issues_sample.jsonl --out model.joblib

# run the server without touching GitHub (logs the labels/comments it WOULD post)
WEBHOOK_SECRET=change-me DRY_RUN=1 uvicorn issuetriage.main:build_app --factory --port 8000
```

On Windows PowerShell set variables with `$env:WEBHOOK_SECRET="change-me"; $env:DRY_RUN="1"`.

To receive real GitHub events locally, expose port 8000 with ngrok or cloudflared, then in your
test repo: Settings > Webhooks > Add webhook, payload URL `https://<tunnel>/webhook`,
content type `application/json`, the same secret, event "Issues". Keep `DRY_RUN=1` for the first runs.
When you are ready for real labels, unset `DRY_RUN` and set `GITHUB_TOKEN` (a fine-grained token with
"Issues: read and write" on the test repo only).

## Use real data

```bash
GITHUB_TOKEN=<your-token> python -m issuetriage.fetch --repo owner/name --pages 5 --out data/real.jsonl
python -m issuetriage.evaluate --data data/real.jsonl
```

Pick a repo that labels issues consistently, and aim for 30+ examples per class. `dup_of` is left empty:
label real duplicates by hand before trusting the duplicate numbers.

## What was tested, and what was not

Tested (locally, by the author):
- 54 pytest tests: signature checks, forged/oversized/invalid payloads, duplicate deliveries, retry after a
  failed delivery, bot and PR events skipped, label/comment logic, LLM output validation and retry, SQLite store.
- Mutation check: deliberately breaking the signature check, idempotency, the low-noise comment rule and the
  bot filter each made tests fail.
- Real `uvicorn` server with signed requests over localhost (DRY_RUN mode).

NOT tested:
- Real calls to the GitHub API. The client is only tested against a mock transport.
- A real webhook coming from GitHub, deployment on Render/Railway, and GitHub App authentication (this uses a token).
- `LLMClassifier` with a real model. Its validation/retry logic is tested with a fake model only.

## Evaluation: read this before quoting any number

The bundled dataset is 76 issues **written by hand by the author of this code** (28 bug, 24 feature, 24 question,
8 true duplicates). It proves the pipeline works end to end. It is not a benchmark, and the numbers below are
probably optimistic. Do not quote them as real-world performance. Run `issuetriage.fetch` and report numbers
from real issues, with N.

```
Classification (5-fold CV, N=76): macro F1 0.89, accuracy 0.89
  min_confidence 0.5 -> 66% of issues auto-labelled, 98% accurate; the rest get "needs-triage"
Duplicates (N=76, 8 true duplicates):
  threshold 0.20 -> precision 0.86, recall 0.75
  threshold 0.30 -> precision 1.00, recall 0.38
```

Known limitations:
- TF-IDF matching misses paraphrases ("dry run option" vs "--dry-run flag"). Embeddings are the next step.
- The duplicate threshold and `alpha` were chosen on this same small set, so they are tuned to it.
- Duplicate search refits TF-IDF on each issue and reads at most 500 stored issues: fine for small repos only.
- Priority is a keyword heuristic, not a model, and is stored but not yet posted to GitHub.
- Only issues opened *after* the service starts are known to the duplicate finder. Backfill is not implemented.

## Security notes

- The webhook secret is compared in constant time; unsigned or wrongly signed requests are rejected before any work.
- Issue text is untrusted. The LLM prompt marks it as such, truncates it, and the reply must match a strict schema.
- `model.joblib` is a pickle file: only load models you trained yourself.
- Keep `GITHUB_TOKEN` and `WEBHOOK_SECRET` in environment variables, never in the repo.