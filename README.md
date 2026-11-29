# Kevra

Kevra is a small decision model for email. For each message it answers four questions with calibrated probabilities, in one forward pass:

| Question | Answers |
|---|---|
| What does the sender intend? | ten intents, five of them harmful |
| Is it bulk? | yes, no |
| Does the recipient want mail like this from this sender? | wanted, neutral, unwanted |
| What should happen to it? | inbox, promotions, warn, quarantine, block |

It is [Qwen3.5-0.8B](https://hf.co/Qwen/Qwen3.5-0.8B), fully fine-tuned to decide instead of write. Each answer is read as the softmax over that question's option tokens, so the model never generates text.

The idea behind it: whether an email belongs in the inbox depends on what the sender wants *and* on whether this person wants it. Spam filters judge only the message, so a one-to-one cold email and a spam blast look alike. Kevra keeps the two judgements apart, blocks only mail that means harm, and moves harmless unwanted mail down instead of throwing it away.

**The full story, with every result in order, is [Building Kevra](docs/building-kevra.md).**

## Results at a glance

Scores on the curated test splits, where `test_time` is mail newer than almost everything in training.

| | Kevra | ModernBERT encoder | XGBoost |
|---|---|---|---|
| Intent agreement with the teacher, val | 98.4% | 98.9% | 98.5% |
| Intent agreement, test_time | **95.5%** | 82.6% | 83.0% |
| Harmful recall, test_time | **95.5%** | 65.8% | 64.4% |
| Calibration error (ECE), test_time | **0.005** | 0.144 | 0.122 |
| Accuracy lost when a corpus is held out (CEAS-08) | **1.5 pts** | – | 3.1 pts |
| Against independent gold labels (390 emails) | 96.7% | 96.9% | 96.2% |

Routing with Kevra's own action (stage 2), mean cost per email from the draft cost table, lower is better:

| split | Kevra stage 2 | Kevra stage 1 + interest prior | cheapest possible given the true labels |
|---|---|---|---|
| val | **0.512** | 0.580 | 0.496 |
| test_time | **0.854** | 0.963 | 0.824 |
| gold | **0.580** | 0.686 | 0.563 |

- Stage 2 closes 78 to 86% of the gap stage 1 left.
- Harmful mail reached the inbox on 0.3% (val) and 0.9% (test_time) of emails.
- No cold email was warned, quarantined or blocked on any split.
- Latency is 154 ms p50 per email on a T4.

## How it works

```
raw mail (Gmail, SpamAssassin, TREC, Nazario, Hugging Face tables)
  │  mailrow.run          parse every source into one row: who, path, links, attachments,
  │                       form, bulk, text, presence flags; hash addresses, domains and IPs
  │  mailrow.recipient    Gmail only: the recipient's history with each sender
  │  mailrow.dedup        exact and MinHash near-duplicate clusters, splits by cluster
  │  mailrow.label        intent and bulk from Clef (Cloudflare's 27B decision model)
  │  mailrow.label curate keep confident labels: 262,036 rows
  ▼
baselines         mailrow.baseline (XGBoost), scripts/kaggle/encoder (ModernBERT)
Kevra stage 1     scripts/kaggle/kevra       intent and bulk, soft targets from Clef
Kevra stage 2     scripts/kaggle/kevra2      interest and action, trained on the cost table
evaluation        mailrow.metrics, mailrow.decision, scripts/eval_decision.py, scripts/score_gold_final.py
```

Training runs on Kaggle GPUs (2 x T4) as batch jobs pushed through the Kaggle API, so nothing depends on a browser tab staying open: write the script locally, push it, let a watcher and Kaggle's email tell you when it's done, pull the outputs back. Data work runs on a cloud VM next to the raw mail.

## Gathering your own mail: the gws fork

The mailboxes were exported with [my fork of the Google Workspace CLI](https://github.com/hallelx2/gws-cli) (branch `hallelx2-main`), and `scripts/export_gmail.py` reads the credentials it exports. The fork is upstream `gws` plus changes offered back as pull requests. The ones this project leans on:

| Change | Why it matters here |
|---|---|
| Named profiles (`gws --profile work …`, `gws auth profiles`) | every account in one binary, each with its own encrypted credentials, so several mailboxes export the same way (upstream PR #989, adopted, plus `auth profiles`) |
| Token cache tied to the credential | a new login with new scopes is used at once, instead of upstream serving the old token and failing with `403 insufficient authentication scopes` (PR #991) |
| Gmail `+read <query>` and `+code` | read the newest matching mails as plain text in one command, pull a one-time code into a shell variable (PR #992) |
| Unlisted APIs by `<api>:<version>` | call any Google API with a Discovery document, which upstream's own error message suggests and never implemented (PR #990) |

The fork's [FORK.md](https://github.com/hallelx2/gws-cli/blob/hallelx2-main/FORK.md) lists every difference, including the Drive, Docs, Meet, Calendar, Forms, Search Console, Analytics and YouTube helpers. The export steps are in [the pipeline skill's export guide](.claude/skills/kevra-pipeline/references/export-mail.md).

## For agents

[AGENTS.md](AGENTS.md) (also read as `CLAUDE.md`) holds the rules for working in this repository, and the [`kevra-pipeline` skill](.claude/skills/kevra-pipeline/SKILL.md) walks an agent through building Kevra on a mailbox, stage by stage, each ending on a check: export, corpora, parse, dedup, label, baselines, Kaggle training, evaluation. Claude Code finds it under `.claude/skills/`, and `.agents/skills` points at the same folder.

## Repository layout

| Path | What it does |
|---|---|
| `mailrow/message.py` | one raw message to one row with every feature group, presence flags and provenance |
| `mailrow/headers.py`, `text.py`, `attachments.py`, `lookalike.py`, `refs.py` | the feature groups: sender identity, path, bulk signals, links and hidden text, attachment tricks, lookalike domains, reference lists |
| `mailrow/sources.py`, `run.py`, `context.py` | readers for every corpus, and the parallel parse to parquet |
| `mailrow/recipient.py` | Gmail second pass: history with each sender, replies |
| `mailrow/check.py`, `check_splits.py` | aggregate reports and privacy scans, no message content |
| `mailrow/dedup.py` | deduplication, near-duplicate clusters, splits |
| `mailrow/label.py` | labelling with Clef on Cloudflare Workers AI, and curating the confident rows |
| `mailrow/features.py`, `baseline.py` | XGBoost inputs and baselines, including held-out-by-source and source-blind runs |
| `mailrow/metrics.py` | scores shared by every model |
| `mailrow/decision.py` | interest labels, the cost table, the policy in code, decision scores |
| `scripts/export_gmail.py` | export a Gmail mailbox as raw RFC 822 plus labels |
| `scripts/kaggle/export_*.py` | build the private Kaggle datasets for each model |
| `scripts/kaggle/xgb*/`, `encoder/`, `kevra/`, `kevra2/` | the Kaggle training scripts and kernel metadata |
| `scripts/eval_decision.py`, `score_gold_final.py`, `compare_xgb_holdout.py` | evaluation across models |
| `tests/` | the pipeline on synthetic mail, no real messages |
| `docs/` | the plan, the codebook and a record of every step |

## Running it

Python 3.11 or later, with [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra test
uv run --extra test python -m pytest
```

The tests build everything from synthetic messages, so they need no data. The data pipeline, in order, on a machine holding the raw corpora:

```bash
python -m mailrow.run --out ~/data/parsed
python -m mailrow.recipient ~/data/parsed
python -m mailrow.check ~/data/parsed
python -m mailrow.dedup ~/data/parsed ~/data/dataset
python -m mailrow.check_splits ~/data/parsed ~/data/dataset
python -m mailrow.label run ~/data/dataset ~/data/labels --gmail all   # needs a Workers AI token in ~/.cf/clef_token
python -m mailrow.label finish ~/data/dataset ~/data/labels --gmail all
python -m mailrow.label curate ~/data/dataset ~/data/labels/labels.parquet ~/data/curated
```

Training scripts under `scripts/kaggle/` run as Kaggle batch jobs. Build the dataset with the matching `export_*.py`, upload it as a private Kaggle dataset, then `kaggle kernels push -p <folder>`. Stage 2 has a builder that writes its settings into the script:

```bash
python scripts/kaggle/kevra2/build.py ~/kevra2_exact exact KEVRA_W_ACTION=5
kaggle kernels push -p ~/kevra2_exact
```

The parser's optional reference files (Tranco ranks, DB-IP country and network, fastText language ID) are described in [docs/parser.md](docs/parser.md). Without them the tests still run and those features come out empty.

## What is not here

- **No mail.** The author's mailboxes, the parsed rows, the curated set and the gold emails never enter the repository.
- **No weights.** Kevra was trained partly on the author's mail, so the trained weights stay private.
- **No keys.** The hashing key, Gmail logins and API tokens stay on the machines that use them.

## Limitations

The main ones, in full at the end of [Building Kevra](docs/building-kevra.md):

- **Intent is distilled from Clef.** Kevra learns Clef's judgement and can't pass it.
- **Only Clef's confident labels were used.** That left out 28% of rows, the hard cases.
- **Rare harmful intents are thin.** Impersonation had 4 training rows and extortion 14.
- **Interest comes from one person's two inboxes.**
- **The cost table is a draft.** Changing it means retraining the action.

## Docs

| | |
|---|---|
| [building-kevra.md](docs/building-kevra.md) | the full story, in order |
| [framing.md](docs/framing.md) | why the project exists |
| [training-plan.md](docs/training-plan.md) | the plan, cost table and evaluation design |
| [intent-codebook.md](docs/intent-codebook.md) | the definition of every label |
| [dataset-breakdown.md](docs/dataset-breakdown.md), [feature-inventory.md](docs/feature-inventory.md) | the data |
| [parser.md](docs/parser.md), [splits.md](docs/splits.md), [labeler-cost.md](docs/labeler-cost.md) | the pipeline |
| [baselines-xgb.md](docs/baselines-xgb.md), [baselines-encoder.md](docs/baselines-encoder.md) | the baselines |
| [kevra-stage1.md](docs/kevra-stage1.md), [kevra-stage2.md](docs/kevra-stage2.md) | Kevra's two stages |

## License

The code is released under the [Apache License 2.0](LICENSE). The public corpora keep their own licences (Nazario's mailboxes and DB-IP Lite are CC-BY-4.0, credit them), and no mail or weights are distributed here.
