---
name: kevra-pipeline
description: Build or rerun Kevra on a mailbox, stage by stage. Use when exporting Gmail with gws, parsing or deduplicating mail, labelling with Clef, training a baseline or Kevra stage 1 or 2 on Kaggle, scoring models on the cost table, or picking up a half-finished run.
---

# Kevra pipeline

Eight stages, each ending on a check. Run them in order. A rerun starts at the first stage whose inputs changed, because every later stage reads the one before it.

Two machines: a **data machine** (a VM or server you control, holding the raw mail, the hashing key and everything under `~/data`) and **Kaggle** for GPU training. The laptop writes code and drives both. The privacy guardrails in `AGENTS.md` hold at every stage.

Settings the code reads: `MAILROW_RAW` (public corpora, default `~/data/raw`), `MAILROW_GMAIL` (exported mailboxes, `~/data/gmail`), `MAILROW_REF` (reference files, `~/data/ref`), `MAILROW_KEY` (hashing key, `~/.gmailcreds/hash_key`), `MAILROW_GMAIL_ALIAS` (profile name to row alias, e.g. `work=gmail_b`), `CF_ACCOUNT_ID`, `KAGGLE_USERNAME`.

## 1. Export the mailboxes

Follow [references/export-mail.md](references/export-mail.md): sign each account into the gws fork as a profile, export its credentials to the data machine, run `scripts/export_gmail.py` once per account into `$MAILROW_GMAIL/<profile>/`.

**Done when** each account's `ids.txt` count equals the messages written across its shards, and a rerun fetches nothing new.

## 2. Gather the public corpora and reference files

Lay the corpora out under `$MAILROW_RAW` as [references/data-sources.md](references/data-sources.md) describes, and the optional reference files under `$MAILROW_REF`. Create the hashing key once with `python -c 'from mailrow.context import make_key; make_key()'`, which writes it owner-only and never prints it. Every hash depends on it, so keep it as long as you may add mail.

**Done when** `python -m mailrow.run --limit 50 --out /tmp/trial` writes rows for every source you expect, with 0 errors.

## 3. Parse

```bash
python -m mailrow.run --out ~/data/parsed
python -m mailrow.recipient ~/data/parsed
python -m mailrow.check ~/data/parsed
```

**Done when** `~/data/parsed/report.md` ends in `PASS`: every message read has a row, and the privacy scan finds 0 unhashed addresses or IPs in mailbox rows. A FAIL names the column and source, so fix the scrubbing in `mailrow/text.py` or `headers.py` and parse again.

## 4. Deduplicate and split

```bash
python -m mailrow.dedup ~/data/parsed ~/data/dataset
python -m mailrow.check_splits ~/data/parsed ~/data/dataset
```

**Done when** `~/data/dataset/report.md` ends in `PASS`: no cluster or exact text in more than one of train, val and test, every time-held-out row in test, and the independent leakage audit under 0.1%.

## 5. Label with Clef and curate

Clef runs on Cloudflare Workers AI. Put a Workers AI token in `~/.cf/clef_token` (mode 600) and set `CF_ACCOUNT_ID`. An OAuth login expires within the hour, so for a long run `scripts/labeler/push_token.sh` keeps the data machine's copy fresh. A scoped API token avoids that.

```bash
python -m mailrow.label run ~/data/dataset ~/data/labels --gmail all --limit 300   # pilot: cost and speed
python -m mailrow.label run ~/data/dataset ~/data/labels --gmail all               # resumes, never relabels
python -m mailrow.label status ~/data/labels
python -m mailrow.label finish ~/data/dataset ~/data/labels --gmail all
python -m mailrow.label curate ~/data/dataset ~/data/labels/labels.parquet ~/data/curated
```

`--gmail all` sends mailbox text to Cloudflare. That is the mailbox owner's decision, made before this step: `none` labels public mail only.

**Done when** the last `run` prints `done:` with 0 failed and a rerun finds nothing left to send, and `~/data/curated/report.md` lists rows per intent and split. Read its "too small to learn" list: those intents can't be learned from this data, and every later report says so.

## 6. Baselines

XGBoost on the data machine or Kaggle (`mailrow/baseline.py`, `scripts/kaggle/xgb/`), the encoder on Kaggle (`scripts/kaggle/export_encoder.py`, `scripts/kaggle/encoder/`). Run them before Kevra: they are the bar Kevra has to clear, and a source model (`baseline.py`, task `source`) tells you whether the inputs give the corpus away.

**Done when** each baseline's `metrics.json` holds val, test_time, gold_cluster and gold, scored by `mailrow/metrics.py`.

## 7. Train Kevra on Kaggle

Every Kaggle run goes through the API, never the browser: [references/kaggle.md](references/kaggle.md) has the loop (private dataset, push, watch, pull) and the limits that bite.

- **Stage 1** (intent and bulk): `scripts/kaggle/export_kevra.py ~/data/curated ~/data/kaggle/sdm-kevra --gmail include`, upload, push `scripts/kaggle/kevra/`. Probe first with `KEVRA_LIMIT` to measure rows per second, then size the full run to one session.
- **Held out by source**: the stage 1 script with `KEVRA_HOLDOUT=<family>`, then `scripts/kaggle/kevra/compare_holdout.py` row for row.
- **Stage 2** (interest and action): `scripts/kaggle/kevra2/upload_data.sh` uploads the export and stage 1's weights, `build.py <dir> exact|grpo [KEY=VALUE…]` writes the kernel, then push.

**Done when** the run's `report.md` says it completed every planned step (a time-budget stop says so at its top), `kevra_stage*.pt` and `preds_<split>.parquet` are pulled to the data machine, and the Kaggle datasets and kernel versions that held mailbox rows are deleted.

## 8. Evaluate and record

```bash
PYTHONPATH=. python scripts/eval_decision.py ~/data/kaggle/sdm-kevra-s2 out.json kevra1=~/kevra_full_out xgb=<preds> enc=<dir>
python scripts/score_gold_final.py <gold labels json> <model preds…>
```

**Done when** every model sits in one table on the same rows, and the result is written into `docs/` with its date, run version, and whether each score is agreement with Clef or against the gold set.
