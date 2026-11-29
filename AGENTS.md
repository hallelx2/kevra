# AGENTS.md

Kevra is a small decision model for email: it reads one message and returns calibrated probabilities for sender intent, bulk, recipient interest and the action (inbox, promotions, warn, quarantine, block). This repository holds the pipeline that builds it from a person's own mailbox plus public corpora, the training scripts, and a record of every step in `docs/`.

**Building Kevra on a mailbox, or rerunning any stage (export, parse, dedup, label, train, evaluate): load the `kevra-pipeline` skill** (`.claude/skills/kevra-pipeline/SKILL.md`). It holds the steps, their order, and the check that ends each one.

## Mail is private data

Every mailbox this pipeline touches holds other people's addresses and conversations. These guardrails hold in every task:

- Raw mail, parsed rows, curated sets, gold emails and trained weights live under `data/` or outside the repository, on machines the mailbox owner controls. The repository holds code, tests on synthetic mail, and aggregate reports.
- Hashing happens in the parser, with a keyed hash whose key stays on the data machine (`MAILROW_KEY`). Reports and docs quote counts and shares, never message content.
- A Kaggle dataset holding someone's mail is created private, and deleted with every kernel version that read it once the run's outputs are saved.
- Credentials (Gmail refresh tokens, the Cloudflare token, the Kaggle token) are read from files into variables and passed on. Print a length at most.

## Working in the code

- `uv run --extra test python -m pytest` runs the suite. It builds everything from synthetic messages and needs no data, so it is the check after any change to `mailrow/`.
- `mailrow/` is one package shared by the data machine, the classical baselines and the Kaggle scripts. Kaggle scripts receive it inside their dataset (`scripts/kaggle/stage_curated.py`, `export_kevra.py`), so a change to `mailrow/metrics.py` or `decision.py` reaches a run only after the dataset is rebuilt.
- Every model is scored with `mailrow/metrics.py` on the same `row_id`s. A new model's numbers are comparable only when they come from those functions on those rows.
- A result goes into `docs/` with its date, the run or notebook version that produced it, and what it does and doesn't measure. Scores against Clef are labelled agreement with Clef, and scores against the gold set are labelled as such.
- Each trainer under `scripts/kaggle/` reads its settings from environment variables at the top of the file (`KEVRA_*`, `ENC_*`). A Kaggle script takes no environment, so `build.py` writes the settings into a copy before the push.
