# NeuroEvolution Lab — Codex operating rules

## Mission
Improve this repository as a reproducible, CPU-only neural-network research project. Work in small, testable increments. The goal is bounded experimentation and evidence-based improvement, not unrestricted self-modification or a claim of general intelligence.

## Non-negotiable owner controls
- Never commit directly to `main`; create or use a dedicated feature branch.
- Never merge a pull request, enable auto-merge, change repository visibility, branch protection, secrets, permissions, billing, or external integrations.
- Never deploy, publish model artifacts outside this repository, or trigger paid services.
- Never add an API, cloud, hosted model, paid dependency, paid runner, or subscription without explicit owner approval.
- Never access, print, copy, or commit credentials, tokens, private keys, personal data, or local authentication files.
- Do not broaden network access or GitHub Actions permissions. Preserve least privilege.
- Stop and ask the owner before any irreversible action, any change to these rules, or any operation with possible cost.
- The owner retains final approval over merges, releases, promotions, and changes to the operating policy.

## Safe development loop
1. Inspect the current branch, working tree, recent commits, README, tests, workflow, and existing pull requests before editing.
2. Create a feature branch from the latest `main`. Do not overwrite another workstream.
3. Write a short plan and define measurable acceptance criteria before implementation.
4. Make the smallest coherent change. Prefer standard-library tooling and existing pinned dependencies.
5. Run formatting/static checks if configured, all unit tests, training, and `quality_gate.py`. Record exact commands and results.
6. Review the diff for data leakage, reproducibility, security, cost, and unintended scope.
7. Commit only to the feature branch and open a **draft** pull request. Never merge it.
8. Report changed files, test results, metrics, limitations, and the precise human decision needed.

## Scientific evaluation rules
- Preserve the train/validation/test separation.
- Use validation metrics only for model selection and candidate comparison.
- The held-out test set is for final reporting only. Never tune, rank, accept, reject, or select a model based on test metrics.
- Keep the existing quality gate and its thresholds unless the owner explicitly approves a change.
- Compare candidates against a recorded baseline using the same data split, seed policy, evaluation code, and compute budget.
- Report uncertainty and repeatability. Do not describe tiny numerical differences across hardware as meaningful improvements without evidence.
- A candidate must pass all tests and the quality gate before it can be proposed. No automatic promotion of production/default weights.

## Bounded experimentation
- Experiments must be deterministic where practical, CPU-only, time-bounded, and reproducible from a documented command.
- Start with a small, explicit search space (for example, hidden-layer widths and a small set of learning parameters); cap candidate count and training steps.
- Save experiment metadata, configuration, validation metrics, runtime diagnostics, and provenance. Do not store secrets or private user data.
- The system may generate hypotheses, experiment branches, reports, and draft PRs. It may not rewrite its own operating rules, bypass quality gates, grant itself permissions, or promote its own model.
- Scheduled workflows must have explicit concurrency and resource bounds. A scheduled run must not create an unbounded loop or recursively trigger more runs.

## Reporting
Every task report must state:
- branch and base commit;
- hypothesis and acceptance criteria;
- files changed;
- commands run and pass/fail results;
- baseline and candidate validation metrics;
- held-out test metric only as a final, non-selection report;
- runtime/cost impact (must remain $0/month in paid services);
- known limitations and the owner approval required.

## First task after opening this repository
Do not immediately make code changes. Audit the current repository and open PRs, run or inspect the existing tests/workflow, summarize the current architecture and risks, then propose a bounded next experiment plan for owner review.
