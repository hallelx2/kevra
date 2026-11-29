# Kevra stage 2

Stage 2 teaches Kevra what to do with an email, not only what it is. It starts from the stage 1 weights and adds two answers: the recipient's interest in the sender (wanted, neutral, unwanted) and an action (inbox, promotions, warn, quarantine, block). The action is trained on the draft cost table in `training-plan.md` section 6. Linear: HAL-6312.

Code:

- `mailrow/decision.py`: the interest labels, the cost table, the policy in code and the decision scores
- `scripts/kaggle/export_kevra.py`: now exports an `interest` column
- `scripts/kaggle/kevra2/train_kevra2.py`: the trainer, with `build.py` to write a pushable kernel and `upload_data.sh` for the two private datasets
- `scripts/eval_decision.py`: scores intent-only models (stage 1, XGBoost, the encoder) on the same decision

## Interest labels

Interest is judged only on the author's mail, from what the author did. The rules are in `mailrow/decision.py` and follow `intent-codebook.md` section 3:

- **Wanted**: the author replied to this email, starred it or filed it under a label of their own. Or the author has written to the sender, has replied to earlier mail from them, or read at least half of at least 5 earlier emails from them.
- **Unwanted**: none of that, and the author deleted this email unread or left at least 20 earlier emails from the sender almost all unread (2% read or less).
- **Neutral**: none of that, with at least 5 earlier emails from the sender.
- **Unknown**: everything else. That covers public mail and senders with little history, so every first contact is unknown unless the author acted on it.

Gmail's "important" flag and its Spam placement are left out, because they are Gmail's guesses. Unread on one email is left out too, because the second account leaves most of its mail unread. Nothing in the export was trashed, so in practice the unwanted evidence is long unread streaks.

Counts on the Gmail rows of the export, 28 Nov 2026:

| split | unknown | wanted | neutral | unwanted |
|---|---|---|---|---|
| train | 5,520 | 9,647 | 50,600 | 5,343 |
| val | 547 | 991 | 5,337 | 565 |
| test_time | 381 | 7,153 | 4,090 | 759 |
| gold_cluster | 27 | 242 | 1,695 | 115 |
| gold | 18 | 36 | 140 | 11 |

Two limits to keep in mind. The history half of the rule reads the same columns as the "Recipient history" line in Kevra's prompt, so for known senders the label is largely readable from the prompt. The this-email half (replied, starred, labelled, deleted) is never in the prompt. And the labels describe one person's two inboxes.

## Costs

The cost of an action is read from the table by the truth's row. Harmful intents take the harmful row whatever the interest. bulk_unsolicited takes the unwanted row. Every other intent takes the row of the recipient's interest. Intent targets are Clef's soft probabilities, so the cost is their expectation over the rows.

A row's cost is fixed without its interest when almost all its intent mass (95% or more) is harmful or bulk unsolicited. Otherwise it needs the interest. When that is unknown, the trainer uses an interest prior by default: per intent, the share of wanted, neutral and unwanted among training rows whose interest is known. `KEVRA_UNKNOWN=skip` leaves those rows out of the action loss instead.

## How the action is trained

Two variants, chosen by `KEVRA_VARIANT`:

- **grpo**: for each email, 8 actions are sampled from the model's own action answer. Each one's reward is minus its cost, scored against the group's mean and spread. The action is a single token, so the 8 samples share one forward pass.
- **exact**: the expected cost under the action answer, minimised directly. GRPO estimates this same objective. With only five actions it can be computed without sampling.

Around the action loss:

- Stage 1's intent and bulk losses stay on as the anchor. There is no reference model to measure drift against, because stage 1 had no action slot.
- Interest gets a log loss on rows where it is known.
- Intent and interest each get a Brier term. A per-email constant in the reward cancels under GRPO's group baseline, so calibration has to be a loss of its own.

## Before stage 2: the decision scores intent-only models already reach

An intent-only model can still choose an action. It takes the action with the lowest expected cost from its intent answer and the interest prior. Scored with `scripts/eval_decision.py` on 28 Nov 2026, with the prior from the export's training rows:

| split | model | mean cost | regret | harmful in inbox | wanted blocked | wanted not in inbox |
|---|---|---|---|---|---|---|
| val | cheapest action given the labels | 0.496 | 0 | 0.0% | 0.1% | 0.6% |
| val | inbox for everything | 2.428 | 1.932 | 100% | 0.0% | 0.0% |
| val | Kevra stage 1 | 0.580 | 0.084 | 0.3% | 0.2% | 18.0% |
| val | XGBoost | 0.580 | 0.084 | 0.5% | 0.1% | 17.1% |
| val | encoder | 0.582 | 0.086 | 0.5% | 0.1% | 17.1% |
| test_time | cheapest action given the labels | 0.824 | 0 | 0.0% | 0.4% | 0.6% |
| test_time | Kevra stage 1 | 0.963 | 0.139 | 1.2% | 0.4% | 1.8% |
| test_time | XGBoost | 1.250 | 0.426 | 2.8% | 0.4% | 1.3% |
| test_time | encoder | 1.257 | 0.433 | 6.0% | 0.4% | 2.7% |
| gold | cheapest action given the labels | 0.563 | 0 | 0.0% | 0.0% | 0.0% |
| gold | Kevra stage 1 | 0.686 | 0.123 | 0.0% | 0.0% | 19.4% |
| gold | XGBoost | 0.690 | 0.126 | 0.0% | 0.0% | 16.7% |
| gold | encoder | 0.681 | 0.118 | 0.0% | 0.0% | 16.7% |

How to read the table:

- **Mean cost** is over rows whose cost needs no prior: interest known, or nearly all harmful or bulk unsolicited.
- **Regret** is the extra cost over the cheapest action given the labels.
- **Harmful** means Clef's top intent is harmful.
- **Wanted** means the interest label is wanted.

On test_time, Kevra stage 1's regret is a third of the baselines'. That is the same gap as its intent accuracy on modern mail. On val and gold the three models tie.

Most of what is left is interest. Even with the right intent, an intent-only model sends 17 to 19% of mail from wanted senders to promotions, because the prior says most marketing is neutral. A wanted sender's marketing in promotions costs 2. Stage 2's interest answer is meant to close that gap.

The full table, Gmail rows split out, is in `~/eval_decision_baselines.json` on the VM.

## Run 1: exact expected cost, 28 Nov 2026

Kernel `sdm-kevra-s2-exact`, action loss weight 5, interest prior for unknown rows, everything else at the defaults. The push asked for a P100, but the report shows Kaggle ran it on 2 x T4. One full epoch over 34,150 training rows took 218 min at 3.1 rows/s, and the whole run took 260 min. No steps were skipped.

The decision, by policy. "model" is Kevra's own action. "code" is the cheapest action from Kevra's intent and interest answers. "code_prior" is the same from the intent answer and the interest prior, which is what stage 1 can do.

| split | Kevra stage 2, own action | stage 2, code | stage 2, code with prior | Kevra stage 1, code with prior | cheapest given the labels |
|---|---|---|---|---|---|
| val | **0.512** | 0.641 | 0.582 | 0.580 | 0.496 |
| test_time | **0.854** | 0.917 | 0.962 | 0.963 | 0.824 |
| gold_cluster | **0.823** | 0.896 | 1.150 | 1.150 | 0.804 |
| gold | **0.580** | 0.707 | 0.686 | 0.686 | 0.563 |

Mean cost per email, on rows whose cost needs no prior. Regret is the extra cost over the last column:

- Kevra stage 1's regret: val 0.084, test_time 0.139, gold 0.123.
- Kevra stage 2's own action: val 0.015, test_time 0.030, gold 0.017.
- So stage 2 closes 78 to 86% of the gap left by stage 1.

Safety numbers for the model's own action:

| | val | test_time |
|---|---|---|
| harmful in the inbox | 0.3% | 0.9% |
| wanted mail quarantined or blocked | 0.1% | 0.4% |
| wanted mail not in the inbox | 5.5% (stage 1 with the prior: 17.3%) | 1.3% |

Agreement with Clef on intent stayed where stage 1 left it:

| | val | test_time | gold_cluster | gold |
|---|---|---|---|---|
| stage 1 | 98.4% | 95.5% | 84.7% | 97.4% |
| stage 2 | 98.4% | 95.3% | 84.3% | 97.2% |

So the anchor held.

Interest answer accuracy is 95.8% on val and 98.3% on test_time. That is expected rather than impressive. Almost every row with known interest is a known sender, and the label is largely readable from the history line. Only 13 val rows and 5 test_time rows are first contacts with a known interest.

Two findings:

- **Kevra's own action beats the policy in code built on its own answers** (val 0.512 against 0.641). The policy in code sends far more mail to the inbox than the cheapest choice would (14,326 val emails against 9,442). This points at the interest answer being too ready to say wanted where the cost table punishes it. The plan had the policy in code as the main path. On this run, the trained action is the better one.
- **The cost table drives what it learned.** Kevra moves most marketing to promotions and puts harmful mail in quarantine, never block. The table costs both at 0 for harmful mail, and quarantine is cheaper when the intent is uncertain.

Latency with all four answers, one email at a time on a T4: p50 154 ms, p95 243 ms at a 512-token body. That is the same as stage 1.

## Run 2: GRPO, and the two compared, 28 Nov 2026

Kernel `sdm-kevra-s2-grpo`, 8 sampled actions per email, action loss weight 1, everything else as run 1. It ran on 2 x T4 and took 229 min for the epoch and 273 min in all.

| split | GRPO, own action | exact, own action | cheapest given the labels |
|---|---|---|---|
| val | 0.517 | 0.512 | 0.496 |
| test_time | 0.871 | 0.854 | 0.824 |
| gold_cluster | 0.829 | 0.823 | 0.804 |
| gold | 0.580 | 0.580 | 0.563 |

The two runs pick the same action for 98 to 99.8% of emails. Paired bootstrap of the per-email cost difference (GRPO minus exact, 2,000 resamples, rows whose cost needs no prior):

| split | rows | difference | 95% interval |
|---|---|---|---|
| val | 7,824 | +0.005 | +0.001 to +0.010 |
| test_time | 13,718 | +0.017 | +0.009 to +0.026 |
| gold_cluster | 2,172 | +0.006 | −0.001 to +0.016 |
| gold | 196 | 0 | 0 to 0 |

Exact is a little better on val and test_time, and the gap is outside the noise there. On test_time GRPO lets more harmful mail reach the user: 1.4% in the inbox against 0.9%, and 5.0% in the inbox or promotions against 2.9%. GRPO blocked or quarantined no wanted mail on any split, against 0.1% on val and 0.4% on test_time for exact.

The comparison is not purely one method against the other. Exact ran with an action weight of 5 and GRPO with 1, because exact's signal was too weak at 1 in the smoke run. GRPO normalises its advantages, so its weight matters less, but that is not tested.

Both stage 2 runs beat everything else. GRPO's sampling costs a little against computing the expectation exactly, which is possible here only because there are five actions. **Exact is the stage 2 Kevra to keep.**

Both runs' outputs are on the VM in `~/kevra2_exact_out` and `~/kevra2_grpo_out`. The weights stay private: they learned from the author's mail.
