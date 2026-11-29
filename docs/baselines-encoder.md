# Baselines: ModernBERT encoder (26 Nov 2026)

Kaggle, notebook `sdm-encoder-baseline` versions 5 and 6, on two T4 GPUs, on the 262,036 curated rows with Gmail included. Code in `scripts/kaggle/encoder/train_encoder.py`, data from `scripts/kaggle/export_encoder.py`. ModernBERT-base (149M parameters) with an intent head and a bulk head, input `Subject + extracted facts + body`, cut at 512 tokens. Every score is agreement with Clef's confident labels, not with a person. Probabilities are temperature-scaled on val.

Version 5 is complete: 2 epochs over 70,018 training rows (each intent capped at 15,000 rows, the dropped rows' weight carried by the kept ones), seed 0, 55 minutes in all. Training ran at 48 rows/s, against 6 rows/s for version 3, which ran out of its 10-hour budget at 92% of one epoch. Version 3's numbers are kept at the end for comparison.

## Version 6: every training row

Version 5 capped the three largest intents at 15,000 training rows each, which left out 146,000 rows, including four in five personal emails. Version 6 trained on all 216,049 rows, two epochs in 150 minutes. One seed each, so differences under about a point may be noise.

| | v6, all rows | v5, capped | XGBoost |
|---|---|---|---|
| val accuracy | 98.9% | 98.3% | 98.5% |
| gold accuracy | 97.9% | 96.9% | 98.2% |
| gold_cluster accuracy | 85.9% | 85.2% | 87.7% |
| gold_cluster `personal_or_work` recall | 12.2% | 7.8% | 31.4% |
| time test accuracy | 82.6% | 83.2% | 83.0% |
| time test harmful recall | 65.8% | 69.7% | 64.4% |
| time test malware recall | 5.5% | 8.1% | 7.3% |
| time test `personal_or_work` recall | 15.7% | 15.1% | 73.1% |

1. **More rows helped familiar mail only.** Val and gold went up. The held-out splits barely moved, and the time test went slightly down.
2. **The cap was not why personal mail is missed.** Five times the personal rows took gold_cluster recall from 7.8% to 12.2%, still far below XGBoost. The missing signal is in the inputs, not the amount of data.
3. **The conclusions below, written for version 5, hold for version 6.**

## What it shows

1. **Reading the text doesn't fix newer mail.** On the time test the encoder scores 83.2% (XGBoost 83.0%), macro-F1 0.390 (0.362), harmful recall 69.7% (64.4%). The gains are small, and two very different models fail on the same rows, so the gap comes from the data more than the features.
2. **The same harmful classes are still missed.** Malware recall is 8.1% (XGBoost 7.3%) and impersonation 0% (0%). Impersonation has 4 training rows, and the time split puts nearly all of it in testing. Phishing is the one harmful class that improved: 73.1% recall on the time test (XGBoost 68.3%).
3. **The time-test drop is in the public mail.** Gmail rows in the time test score 96.2% (ECE 0.017). Public rows score 59.7% (macro-F1 0.212, ECE 0.357). Newer public corpora are where the model breaks, not newer personal mail.
4. **The encoder is worse than XGBoost on personal mail.** `personal_or_work` recall is 7.8% on gold_cluster (XGBoost 31.4%) and 15.1% on the time test (XGBoost 73.1%). Overall gold_cluster accuracy is 85.2% (87.7%) with ECE 0.107 (0.085). The misses go to `transactional`: 434 of the 438 missed on gold_cluster, and 320 of the 482 on the time test. Version 3 had the same 7.8% without the cap, so the cap is not the cause. One guess, not yet tested: XGBoost sees the `hist_` columns (earlier mail with the sender), and the encoder's text doesn't include them.
5. **On familiar mail the two models tie.** Val is 98.3% (XGBoost 98.5%) with ECE 0.003 (0.001). Gold is 96.9% (98.2%), with every harmful gold row caught.
6. **The complete run barely moved the numbers from version 3.** Time test 83.2% vs 82.5%, gold_cluster 85.2% vs 85.2%, val 98.3% vs 98.6%. The second epoch improved val log loss from 0.076 to 0.064, but the held-out splits stayed where they were. More epochs of the same data won't close the gap.

## Bugs found

Found after version 3 and fixed in `train_encoder.py` before version 5. Checked with three CPU smoke runs on the VM: a complete run, one stopped by the time budget, and a resume from that checkpoint, which reproduced the first epoch's val loss exactly. Version 5 is the first GPU run of the fixed code.

1. **bf16 on a T4.** `torch.cuda.is_bf16_supported()` returns true on a T4 because torch can emulate bf16. Training ran at 6 rows/s and scoring at 15. bf16 is now used only on compute 8.0 and later, so the T4 runs fp16 with loss scaling. A 4,000-row probe (version 4) measured 21 rows/s training and about 65 rows/s scoring.
2. **Class weights depended on the micro-batch size.** Weighted cross-entropy with `reduction="mean"` divides by the weights inside each micro-batch, not across the 32-row step. A rare row's pull grew as the micro-batch shrank, and changed again whenever an out-of-memory error halved it. On a test batch, the loss at micro-batch 8 was 1.8 times the true full-batch loss. The loss is now summed and divided by the whole step's weight, which gives the same value at every micro-batch size.
3. **The time budget kept no time for scoring.** Training ran until 10 hours had passed and only then scored, at whatever speed scoring happened to run. Training now stops when the time left equals the measured scoring time plus 30%.
4. **A partial epoch was reported as a full one.** Version 3's "best epoch 1" had seen 92% of the training rows. The report and `metrics.json` now record the epochs seen, and an incomplete run says so at the top.
5. **Val was scored twice.** It was scored at the end of the epoch and again after reloading the best weights. The predictions from the best epoch are now kept and reused.
6. **No seed.** torch and numpy are now seeded (`ENC_SEED`, default 0).
7. **A run couldn't survive the 12-hour session limit.** Training now writes a checkpoint every 45 minutes and at each epoch end, and `ENC_RESUME=1` continues from it. Version 5 finished in one session, so resume hasn't been needed on Kaggle yet.

## Checked and not a bug

- **Bulk labels for Gmail conversations.** 4,996 rows have no Clef bulk score. All of them are Gmail conversations labelled by rule, not by Clef, and the export treats them as not bulk, which is correct.
- **Intent labels.** Every row has one of the ten intents, and the export stores them as integers.
- **Exact duplicates.** 0.23% of val texts also appear in train, and none from the time test, gold or gold_cluster. 43 texts appear more than once with different intent labels.

## Limitations to carry forward

- **The model reads less than Clef did.** Clef saw 8,000 body characters, XGBoost 6,000 and the encoder 3,000, cut again at 512 tokens. About a third of training emails pass 512 tokens (2,000 characters used as the measure). When Clef's label rests on text past the cut, the encoder has to guess.
- **Val does three jobs.** It picks the epoch, fits the temperature and is reported. XGBoost uses val the same way, through early stopping. The val numbers are slightly optimistic, and the held-out sets are the ones to read.
- **Hard labels.** Both baselines train on Clef's top intent. Qwen stage 1 is planned to use Clef's full probabilities (`training-plan.md` section 6).
- **Sender and link domains are in the text.** These can identify a corpus, the same shortcut XGBoost showed. The held-out-by-source run measures it.

## Full results (version 6)

Best epoch 2 (2.00 epochs seen), all 216,049 training rows, max length 512, 2 GPUs, 150 min, Gmail included. Temperatures: intent 1.34, bulk 1.36.

| split | n | accuracy | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier | bulk accuracy |
|---|---|---|---|---|---|---|---|---|---|
| gold | 390 | 97.9% | 0.987 | 100.0% | 0.0% | 0.014 | 0.017 | 0.031 | 96.7% |
| gold:gmail | 205 | 96.1% | 0.720 | – | 0.0% | 0.026 | – | 0.059 | – |
| gold:public | 185 | 100.0% | 1.000 | 100.0% | 0.0% | 0.005 | – | 0.001 | – |
| gold_cluster | 3,022 | 85.9% | 0.836 | 97.4% | 0.0% | 0.103 | 0.113 | 0.166 | 99.0% |
| gold_cluster:gmail | 2,079 | 79.7% | 0.484 | 33.3% | 0.0% | 0.149 | – | 0.236 | – |
| gold_cluster:public | 943 | 99.6% | 0.998 | 100.0% | 0.0% | 0.004 | – | 0.010 | – |
| test_time | 19,173 | 82.6% | 0.368 | 65.8% | 0.4% | 0.144 | 0.156 | 0.319 | 86.0% |
| test_time:gmail | 12,383 | 96.3% | 0.649 | 87.7% | 0.3% | 0.023 | – | 0.059 | – |
| test_time:public | 6,790 | 57.5% | 0.274 | 65.6% | 0.6% | 0.366 | – | 0.792 | – |
| val | 23,402 | 98.9% | 0.832 | 98.2% | 0.0% | 0.002 | 0.006 | 0.017 | 95.7% |
| val:gmail | 7,440 | 97.9% | 0.829 | 75.0% | 0.0% | 0.006 | – | 0.034 | – |
| val:public | 15,962 | 99.4% | 0.833 | 98.5% | 0.1% | 0.001 | – | 0.010 | – |

Per intent, recall / precision (support):

| intent | gold | gold_cluster | test_time | val |
|---|---|---|---|---|
| malware_delivery | 100.0% / 100.0% (2) | – | 5.5% / 70.5% (779) | 86.4% / 88.6% (81) |
| credential_phishing | 100.0% / 100.0% (9) | 97.4% / 100.0% (151) | 69.3% / 91.3% (5,161) | 97.9% / 98.6% (573) |
| impersonation | – | – | 0.0% / – (174) | – |
| extortion | – | – | 0.0% / – (2) | 0.0% / – (2) |
| advance_fee_fraud | 100.0% / 100.0% (3) | 100.0% / 100.0% (2) | 61.1% / 10.8% (18) | 99.1% / 99.8% (647) |
| transactional | 98.0% / 90.7% (50) | 99.9% / 69.6% (961) | 98.8% / 94.2% (8,689) | 98.1% / 96.4% (1,382) |
| marketing | 99.4% / 99.4% (154) | 100.0% / 99.5% (980) | 93.5% / 94.9% (3,762) | 99.2% / 98.9% (7,057) |
| bulk_unsolicited | 98.3% / 100.0% (58) | 98.9% / 100.0% (453) | 60.0% / 0.2% (5) | 99.8% / 99.5% (5,045) |
| cold_outreach | 100.0% / 100.0% (1) | – | 33.3% / 100.0% (15) | 66.7% / 70.6% (18) |
| personal_or_work | 95.6% / 98.2% (113) | 12.2% / 96.7% (475) | 15.7% / 26.1% (568) | 98.6% / 99.1% (8,597) |

## Full results (version 5)

Best epoch 2 (2.00 epochs seen), 70,018 training rows (cap 15,000 per intent), max length 512, 2 GPUs, 55 min, Gmail included. Temperatures: intent 1.31, bulk 1.47.

| split | n | accuracy | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier | bulk accuracy |
|---|---|---|---|---|---|---|---|---|---|
| gold | 390 | 96.9% | 0.942 | 100.0% | 0.0% | 0.021 | 0.024 | 0.044 | 95.9% |
| gold:gmail | 205 | 95.1% | 0.690 | – | 0.0% | 0.040 | – | 0.071 | – |
| gold:public | 185 | 98.9% | 0.992 | 100.0% | 0.0% | 0.015 | – | 0.014 | – |
| gold_cluster | 3,022 | 85.2% | 0.765 | 98.0% | 0.1% | 0.107 | 0.119 | 0.200 | 98.7% |
| gold_cluster:gmail | 2,079 | 78.7% | 0.458 | 50.0% | 0.2% | 0.161 | – | 0.280 | – |
| gold_cluster:public | 943 | 99.4% | 0.939 | 100.0% | 0.0% | 0.028 | – | 0.022 | – |
| test_time | 19,173 | 83.2% | 0.390 | 69.7% | 0.4% | 0.136 | 0.149 | 0.305 | 85.5% |
| test_time:gmail | 12,383 | 96.2% | 0.700 | 87.7% | 0.4% | 0.017 | – | 0.056 | – |
| test_time:public | 6,790 | 59.7% | 0.212 | 69.6% | 0.7% | 0.357 | – | 0.761 | – |
| val | 23,402 | 98.3% | 0.799 | 98.3% | 0.2% | 0.003 | 0.009 | 0.026 | 94.8% |
| val:gmail | 7,440 | 97.2% | 0.671 | 75.0% | 0.1% | 0.010 | – | 0.045 | – |
| val:public | 15,962 | 98.9% | 0.804 | 98.6% | 0.2% | 0.003 | – | 0.018 | – |

Per intent, recall / precision (support):

| intent | gold | gold_cluster | test_time | val |
|---|---|---|---|---|
| malware_delivery | 100.0% / 100.0% (2) | – | 8.1% / 61.8% (779) | 91.4% / 82.2% (81) |
| credential_phishing | 100.0% / 100.0% (9) | 98.0% / 96.7% (151) | 73.1% / 91.8% (5,161) | 97.7% / 97.2% (573) |
| impersonation | – | – | 0.0% / – (174) | – |
| extortion | – | – | 0.0% / – (2) | 0.0% / – (2) |
| advance_fee_fraud | 100.0% / 100.0% (3) | 50.0% / 100.0% (2) | 61.1% / 9.5% (18) | 99.2% / 98.3% (647) |
| transactional | 98.0% / 90.7% (50) | 100.0% / 68.7% (961) | 98.8% / 95.4% (8,689) | 99.1% / 94.3% (1,382) |
| marketing | 98.7% / 98.1% (154) | 99.9% / 99.5% (980) | 91.2% / 95.9% (3,762) | 98.7% / 98.5% (7,057) |
| bulk_unsolicited | 98.3% / 100.0% (58) | 98.9% / 100.0% (453) | 80.0% / 0.2% (5) | 99.4% / 99.0% (5,045) |
| cold_outreach | 100.0% / 50.0% (1) | – | 53.3% / 88.9% (15) | 77.8% / 30.4% (18) |
| personal_or_work | 92.9% / 97.2% (113) | 7.8% / 97.4% (475) | 15.1% / 28.5% (568) | 97.4% / 99.1% (8,597) |

## Version 3 results (incomplete, before the fixes)

92% of one epoch, all training rows, bf16 emulated on one T4, no seed. Temperatures: intent 1.19, bulk 1.08.

| split | n | accuracy | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier | bulk accuracy |
|---|---|---|---|---|---|---|---|---|---|
| gold | 390 | 97.2% | 0.983 | 100.0% | 0.0% | 0.023 | 0.019 | 0.044 | 95.9% |
| gold:gmail | 205 | 95.1% | 0.690 | – | 0.0% | 0.036 | – | 0.075 | – |
| gold:public | 185 | 99.5% | 0.998 | 100.0% | 0.0% | 0.010 | – | 0.009 | – |
| gold_cluster | 3,022 | 85.2% | 0.823 | 97.4% | 0.0% | 0.130 | 0.137 | 0.246 | 98.9% |
| gold_cluster:gmail | 2,079 | 78.7% | 0.465 | 33.3% | 0.0% | 0.190 | – | 0.354 | – |
| gold_cluster:public | 943 | 99.6% | 0.998 | 100.0% | 0.0% | 0.002 | – | 0.009 | – |
| test_time | 19,173 | 82.5% | 0.379 | 64.3% | 0.3% | 0.138 | 0.147 | 0.308 | 85.6% |
| test_time:gmail | 12,383 | 96.2% | 0.684 | 84.2% | 0.4% | 0.027 | – | 0.060 | – |
| test_time:public | 6,790 | 57.3% | 0.205 | 64.1% | 0.1% | 0.344 | – | 0.760 | – |
| val | 23,402 | 98.6% | 0.834 | 98.2% | 0.1% | 0.002 | 0.006 | 0.022 | 95.1% |
| val:gmail | 7,440 | 97.3% | 0.773 | 62.5% | 0.0% | 0.007 | – | 0.041 | – |
| val:public | 15,962 | 99.2% | 0.837 | 98.7% | 0.1% | 0.002 | – | 0.013 | – |

Per intent, recall / precision (support):

| intent | gold | gold_cluster | test_time | val |
|---|---|---|---|---|
| malware_delivery | 100.0% / 100.0% (2) | – | 5.6% / 72.1% (779) | 87.7% / 89.9% (81) |
| credential_phishing | 100.0% / 100.0% (9) | 97.4% / 100.0% (151) | 68.3% / 91.4% (5,161) | 96.9% / 97.2% (573) |
| impersonation | – | – | 0.0% / – (174) | – |
| extortion | – | – | 0.0% / – (2) | 0.0% / – (2) |
| advance_fee_fraud | 100.0% / 100.0% (3) | 100.0% / 100.0% (2) | 55.6% / 13.7% (18) | 99.4% / 99.7% (647) |
| transactional | 98.0% / 90.7% (50) | 100.0% / 68.5% (961) | 98.9% / 92.8% (8,689) | 99.0% / 93.7% (1,382) |
| marketing | 99.4% / 98.1% (154) | 100.0% / 99.5% (980) | 94.3% / 91.2% (3,762) | 99.0% / 98.5% (7,057) |
| bulk_unsolicited | 98.3% / 98.3% (58) | 98.9% / 100.0% (453) | 80.0% / 0.2% (5) | 99.6% / 99.3% (5,045) |
| cold_outreach | 100.0% / 100.0% (1) | – | 46.7% / 87.5% (15) | 72.2% / 72.2% (18) |
| personal_or_work | 92.9% / 98.1% (113) | 7.8% / 100.0% (475) | 14.4% / 24.4% (568) | 97.8% / 99.2% (8,597) |
