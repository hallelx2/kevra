# Kevra stage 1

Kevra is the System One model: Qwen3.5-0.8B fine-tuned to answer the intent and bulk questions in one forward pass, each answer read from its option tokens. Code: `scripts/kaggle/kevra/train_kevra.py`, data from `scripts/kaggle/export_kevra.py` (private Kaggle dataset `sdm-kevra`, Gmail included, deleted after training per `training-plan.md` section 9).

## Probes, 26 Nov 2026

Two runs on 3,000 rows per split, 2 x T4.

**Probe 1** stopped after one training step. Scoring speed was timed while the Triton kernels were still compiling (1.5 rows/s instead of about 7.5), so the time budget thought scoring would take 3 hours. The CPU latency bench then crashed, because flash-linear-attention's kernels are GPU-only. Both fixed in 330c67b: scoring is timed after a warm-up, and the CPU bench runs in its own process with flash-linear-attention blocked.

**Probe 2** ran end to end.

| | |
|---|---|
| Decoder | 752M parameters, 498M trained (embeddings frozen) |
| Kernels | flash-linear-attention passes its check on the T4 and is used |
| Precision | fp16 autocast, 0 steps with non-finite answers |
| GPU memory | 10.0 GB peak of 14.6, micro-batch 4 with gradient checkpointing |
| Prompt length | median 503 tokens at a 512-token body budget, p95 744; 34% of bodies cut |
| Training speed | 2.5 rows/s on both GPUs together |
| Scoring speed | 7.5 rows/s, batched |

After 3,000 training rows (94 steps), agreement with Clef on the probe's 3,000-row samples: val 94.8%, test_time 83.4%, gold_cluster 80.4%, gold 92.8%. These are samples of each split, not the rows the baselines were scored on, so they are not yet comparable.

Body budget, same trained model, 500 val rows:

| body tokens | val accuracy | log loss |
|---|---|---|
| 128 | 93.0% | 0.264 |
| 256 | 93.2% | 0.257 |
| 512 | 94.2% | 0.250 |
| 1024 | 94.4% | 0.248 |

Latency, one email at a time:

| body tokens | prompt tokens | T4 p50 | T4 p95 | CPU p50 (4 threads) | CPU p95 |
|---|---|---|---|---|---|
| 128 | 274 | 103 ms | 121 ms | 2.1 s | 2.5 s |
| 256 | 363 | 136 ms | 155 ms | 2.7 s | 3.3 s |
| 512 | 480 | 157 ms | 233 ms | 4.3 s | 5.1 s |
| 1024 | 610 | 158 ms | 390 ms | 4.4 s | 9.1 s |

What it shows:

1. **On a GPU, Kevra decides in about 0.1 to 0.16 s.** On a 4-thread CPU it takes 2 to 4 s, because the linear-attention layers fall back to plain PyTorch there. A CPU deployment of the 0.8B model is not usable per email as it stands.
2. **Training is slow.** At 2.5 rows/s, one pass over all 216,049 training rows is about 24 hours, three Kaggle sessions and most of a week's GPU quota. Capping the common intents at 12,000 rows each (weighted back up, as the encoder's cap did) is 59,723 rows, about 6.6 hours, one session.
3. **A longer body helps a little.** 128 to 1,024 tokens moves val accuracy 1.4 points, on a model trained at 512.

## Full run, 26–27 Nov 2026

Kaggle `sdm-kevra-stage1` version 3, 2 x T4. One pass over 59,723 training rows: each intent capped at 12,000, and each kept row weighted up by full / kept, so marketing rows count 5.6 times, bulk 3.9, personal 6.5 and transactional 1.1. Body budget 512 tokens. Training took 316 minutes at 3.5 rows/s, and the whole run took 374. There were 0 steps with non-finite answers. Temperatures were intent 0.47 and bulk 0.42. Same rows and the same `metrics.py` as the baselines, and every score is agreement with Clef.

| | Kevra | encoder v6 | XGBoost |
|---|---|---|---|
| val accuracy | 98.4% | 98.9% | 98.5% |
| gold accuracy | 97.4% | 97.9% | 98.2% |
| gold_cluster accuracy | 84.7% | 85.9% | 87.7% |
| gold_cluster `personal_or_work` recall | 7.8% | 12.2% | 31.4% |
| time test accuracy | **95.5%** | 82.6% | 83.0% |
| time test, public rows | **89.2%** | 57.5% | – |
| time test macro-F1 | **0.535** | 0.368 | 0.362 |
| time test harmful recall | **95.5%** | 65.8% | 64.4% |
| time test malware recall | **65.0%** | 5.5% | 7.3% |
| time test phishing recall | **95.6%** | 69.3% | 68.3% |
| time test `personal_or_work` recall | **80.6%** | 15.7% | 73.1% |
| time test ECE | **0.005** | 0.144 | 0.122 |
| cold outreach recall, time test / val / gold | **14/15, 18/18, 1/1** | 5/15, 12/18, 1/1 | 1/15, 5/18, 0/1 |
| cold outreach precision, time test / val | 46.7%, 33.3% | 100%, 70.6% | 50.0%, 55.6% |

The full tables, with the per-intent results, are in the run's `report.md`. Kaggle outputs are on the VM at `~/kevra_full_out`, and the predictions are in `preds_*.parquet`.

What it shows:

1. **Kevra holds up on newer mail, where both baselines broke.** On the time test it agrees with Clef on 95.5% of rows, against 82.6% and 83.0%. The gain is almost all in the newer public corpora (89.2% against 57.5%), which is where the encoder doc located the failure. Harmful recall goes from about 65% to 95.5%, and the probabilities stay calibrated (ECE 0.005 against 0.14).
2. **On familiar mail the three models tie.** Val and gold sit within a point of each other. Kevra is slightly lower on val, after one pass over a quarter of the rows.
3. **Cold outreach is now found, but it is over-called.** Kevra finds 33 of 34 cold emails on the time test and val, where XGBoost found 6. Most of its false positives are personal mail from strangers' public corpora: 33 on val and 8 on the time test. A Cold Mail folder would need a threshold set on the cost table, not argmax.
4. **The gold_cluster personal-mail failure is unchanged.** All 438 misses go to `transactional`, and all of them are Gmail. The encoder failed the same way (434 of its 438 misses went to `transactional`); whether they are the same rows is unchecked. Kevra has the history line and still misses them. So this cluster needs a look at the labels before more training. A guess, not yet checked: Clef called personal mail that reads like a receipt or a notification.
5. **Impersonation is still 0%.** All 174 time-test rows go to `advance_fee_fraud`, a neighbouring scam class. There are 4 training rows. Malware misses mostly go to phishing (158 of 272), which is still a harmful class.
6. **A longer body helps little.** Val accuracy goes from 98.1% at 128 tokens to 98.7% at 512 and to 98.7% at 1,024.
7. **Latency is unchanged from the probe.** A T4 takes 103 to 149 ms (p50) and a 4-thread CPU takes 2.1 to 3.9 s.

The val samples (1,000 rows) read 98.0%, 97.7% and 98.7% at the three checks during the pass, while the learning rate decayed to zero. Neither the trend nor finding 4 points to more rows of the same data as the next fix. The encoder showed that five times the personal rows moved gold_cluster by 4 points.

The held-out-by-source run below tests whether Kevra recognises the corpus, the shortcut XGBoost showed.

## Held out by source, 27 Nov 2026

Kaggle `sdm-kevra-holdout-ceas08` version 1, 2 x T4, same settings as the full run (cap 12,000 per intent, one pass, body budget 512) with `KEVRA_HOLDOUT=ceas08`. Every near-duplicate cluster that touches CEAS-08 left train and val: 22,770 train rows and 2,462 val rows, 25,232 in all, none of them Gmail. Training took 314 minutes on 59,639 rows and the run took 380. Temperatures were intent 0.48 and bulk 0.44.

The full run scored the 2,462 CEAS-08 val rows after training on CEAS-08. This run scored the same rows without having seen it. `scripts/kaggle/kevra/compare_holdout.py` compares them row for row, with a 2,000-draw bootstrap on the gap.

| 2,462 CEAS-08 val rows | CEAS-08 in training | CEAS-08 held out |
|---|---|---|
| accuracy | 99.6% | 98.1% |
| errors | 10 | 46 |
| macro-F1 | 0.944 | 0.799 |
| log loss | 0.017 | 0.053 |
| ECE | 0.007 | 0.007 |
| marketing recall (229) | 98.7% | 90.8% |
| transactional recall (13) | 100% | 61.5% |
| personal_or_work recall (1,221) | 99.5% | 98.8% |
| bulk_unsolicited recall (991) | 99.9% | 99.8% |
| harmful rows found (6) | 6 | 5 |

The accuracy gap is 1.5 points, 95% interval 0.9 to 2.0. Of the rows only one run got right, 42 went to the run that trained on CEAS-08 and 6 to the held-out run.

On all 25,232 held rows (val and train together) the held-out run agrees with Clef on 98.3%, macro-F1 0.734, ECE 0.006. Harmful recall is 81.7%, on 71 harmful rows.

Everywhere else the two runs match. On the 20,940 other val rows, the held-out run scores 98.5% against 98.3%. Time test is 95.7% against 95.5%, gold 97.7% against 97.4%, and gold_cluster 84.8% against 84.7%. Gaps of 0.1 to 0.3 points between two runs of the same recipe are the run-to-run noise, and leaving CEAS-08 out costs nothing on the other sets.

What it shows:

1. **Kevra does not depend on recognising the corpus.** On a corpus it never saw, it agrees with Clef on 98.1%, the same as on the other val sources it did train on (98.5%). XGBoost named the corpus family 98.6% of the time and fell from 98.5% to 83.0% on newer mail. Kevra held 95.5% there, and this run says that lead does not come from source memory.
2. **Training on a source does buy a little.** With CEAS-08 in training, Kevra scored 99.6% on it, above its other val sources. Held out, errors go from 10 to 46. That is the size of the familiarity effect, about 1.5 points, not the 15 points XGBoost lost.
3. **The held-out errors are judgement calls, not collapse.** 17 of the 46 are marketing read as personal and 14 are personal read as bulk. Calibration holds (ECE 0.007 both ways), though log loss triples, so Kevra is surer of its answers on a corpus it trained on.
4. **The harmful numbers are too small to read.** CEAS-08 has 6 harmful val rows and 71 harmful rows in all. The 81.7% harmful recall is on 71 rows, with malware 24 of 32 and extortion 0 of 4.

Two limits. CEAS-08 is mostly bulk mail and ham (10,062 bulk and 12,271 personal of the 25,232), so this tests those intents far more than the harmful ones. Whether Qwen saw CEAS-08 in pretraining is unchecked, and this run cannot rule it out.

## The gold set with final labels, 28 Nov 2026

The author does not hand-label, so the 390 gold emails were labelled by Claude against `intent-codebook.md`, without seeing Clef's label or any model's answer. The author looked through all 390 and changed none; they were read, not each confirmed. Claude agreed with Clef on 373 (95.6%). 15 of the 17 differences are Gmail, and 11 of them are Clef calling automated mail personal_or_work (Claude: 7 transactional, 4 marketing). Scored with `scripts/score_gold_final.py`:

| model | vs final gold | macro-F1 | harmful recall | ECE | vs Clef |
|---|---|---|---|---|---|
| Kevra | 96.7% | 0.933 | 13 of 13 | 0.027 | 97.4% |
| Kevra, CEAS-08 held out | 96.9% | 0.934 | 13 of 13 | 0.023 | 97.7% |
| encoder v6 | 96.9% | 0.934 | 13 of 13 | 0.019 | 97.2% |
| XGBoost | 96.2% | 0.929 | 13 of 13 | 0.023 | 98.2% |
| XGBoost, source-blind | 95.4% | 0.922 | 13 of 13 | 0.022 | 97.2% |

On 390 emails one email is 0.26 points, so the models tie. XGBoost was the closest to Clef and loses the most against the final labels, which fits a model that copied Clef's quirks most closely. The gold set is mostly familiar kinds of mail and has 13 harmful emails, so it can't separate the models. The time test is where they differ.
