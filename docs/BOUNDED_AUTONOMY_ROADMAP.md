# NeuroEvolution Lab — bounded autonomy roadmap

## Current baseline
The repository is a small NumPy CPU-only experiment for the synthetic function `y = x1 * x2`. The current README documents fixed-seed training, train/validation/test separation, validation-MSE model selection, a validation quality gate, and GitHub Actions. A repeated scheduled run with unchanged code and seed reproduces the same experiment; it does not by itself discover new architectures.

## Phase 1 — connect Codex safely
- Open this repository as a local project in Codex Desktop.
- Sign in with the user's ChatGPT account; do not use an API key because that can incur usage-based charges.
- Keep Codex local to the selected repository folder and grant only the permissions needed for reading, editing the project, and running local tests.
- Start with a read-only audit. Follow `AGENTS.md`.

## Phase 2 — establish reproducible experiments
- Record a baseline configuration and metrics.
- Add a bounded experiment manifest describing candidate architectures, seeds, training limits, and acceptance criteria.
- Add tests proving that held-out test metrics cannot influence candidate selection.
- Ensure each run records configuration, environment, seed, validation score, runtime, and artifact checksum.

## Phase 3 — bounded proposal-and-test loop
- Generate a small finite set of candidate configurations.
- Train and evaluate candidates using the same train/validation split.
- Select candidates only by validation MSE and the existing quality gate.
- Produce a comparison report and a draft pull request; do not promote weights or merge automatically.
- Stop when the candidate budget is exhausted, a test fails, a quality gate fails, or an owner decision is needed.

## Phase 4 — owner-controlled promotion
- The owner reviews the report, code diff, and draft PR.
- Only after explicit owner approval may a candidate be merged or designated as the new baseline.
- Keep rollback instructions and preserve the previous baseline artifact.

## Hard limits
- $0/month in paid services unless the owner separately authorizes a change.
- No paid APIs, cloud compute, hosted training, or paid CI runners.
- No unrestricted web scraping, external data collection, or access to personal devices/accounts.
- No automatic merge, release, deployment, model promotion, or permission escalation.
- The system cannot modify its own guardrails.
