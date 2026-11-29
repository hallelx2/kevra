# Baselines: XGBoost (25 Nov 2026)

Kaggle T4, notebook `sdm-xgb-baseline` version 5, on the 262,036 curated rows (`curated-report.md`). Code in `mailrow/baseline.py`, features in `mailrow/features.py`. Every score is agreement with Clef's confident labels, not with a person: the gold split still holds Clef labels until it is hand-labelled. Probabilities are temperature-scaled on val.

## What it shows

1. **Intent is easy on mail like the training mail and much harder on newer mail.** Agreement with Clef is 98.5% on val and 83.0% on the time test. Macro-F1 drops from 0.87 to 0.36. Harmful recall drops from 97.2% to 64.4%.
2. **Newer harmful mail is mostly missed.** On the time test, malware recall is 7.3% (779 rows), impersonation 0% (174 rows, 4 in training), phishing 68.3%. These are the classes the time split moves into testing (`training-plan.md` section 12, item 5).
3. **Cold outreach is barely learned.** Recall is 27.8% on val (18 rows) and 6.7% on the time test (15 rows), from 265 training rows.
4. **The inputs give the source away.** A model given the same inputs names the corpus family 98.6% of the time on val (majority 31.8%). The top signals are presence flags, recipient history and dates in the text. So the intent model could lean on which dataset an email came from. The held-out-by-source runs below measure how much of the score that is.
5. **Presence flags alone don't carry over.** They reach 60.2% on val (majority 36.7%) but 25.0% on the time test, under the majority. The shortcut they offer exists in the old corpora and fails on newer mail.
6. **Calibration holds on familiar mail only.** ECE is 0.001 on val and 0.122 on the time test, where the model is overconfident.

## Held out by source, 28 Nov 2026

Each run held one corpus family out of train and val (`mailrow.baseline --holdout`, every near-duplicate cluster touching it included), with the published inputs and with source-blind inputs (`--blind`, `mailrow/features.py`). The CEAS-08 pair ran on the VM CPU, the rest on Kaggle (`sdm-xgb-holdout` version 1). `scripts/compare_xgb_holdout.py` scores every model on the same row_ids, with a 2,000-draw bootstrap on each drop.

The held family's val rows, which the published baseline scored after training on that family:

| family | model | accuracy | macro-F1 | harmful recall | ECE |
|---|---|---|---|---|---|
| CEAS-08 (2,462) | XGBoost, family in training | 99.2% | 0.686 | 4 of 6 | 0.010 |
| | XGBoost, held out | 96.1% | 0.528 | 2 of 6 | 0.010 |
| | XGBoost, held out, source-blind | 96.2% | 0.535 | 2 of 6 | 0.009 |
| | Kevra, family in training | 99.6% | 0.944 | 6 of 6 | 0.007 |
| | Kevra, held out | 98.1% | 0.799 | 5 of 6 | 0.007 |
| Enron (2,472) | XGBoost, family in training | 98.1% | 0.882 | 97.0% of 166 | 0.009 |
| | XGBoost, held out | 94.6% | 0.751 | 95.8% of 166 | 0.037 |
| | XGBoost, held out, source-blind | 94.9% | 0.693 | 96.4% of 166 | 0.015 |
| TREC-07 (3,542) | XGBoost, family in training | 99.4% | 0.918 | 82.1% of 39 | 0.004 |
| | XGBoost, held out | 94.8% | 0.779 | 74.4% of 39 | 0.007 |
| | XGBoost, held out, source-blind | 94.6% | 0.784 | 76.9% of 39 | 0.010 |

Accuracy lost by holding the family out, 95% interval:

| | CEAS-08 | Enron | TREC-07 |
|---|---|---|---|
| XGBoost | 3.1 [2.4, 3.8] | 3.6 [2.8, 4.4] | 4.6 [3.9, 5.3] |
| XGBoost, source-blind | 3.0 [2.3, 3.7] | 3.2 [2.5, 4.0] | 4.8 [4.1, 5.5] |
| Kevra | 1.5 [0.9, 2.0] | – | – |

The held family's train rows tell the same story: 96.3%, 94.4% and 94.7% with the published inputs, 96.1%, 96.1% and 94.3% source-blind.

Source-blind inputs on the usual splits, nothing held out:

| | val | time test | gold_cluster | gold |
|---|---|---|---|---|
| published inputs | 98.5% | 83.0% | 87.7% | 98.2% |
| source-blind | 98.2% | 80.3% | **97.6%** | 97.2% |

On the time test the blind model's macro-F1 is 0.317 (0.362 published) and harmful recall 60.1% (64.4%).

Blind mode dropped 11,547 of 50,392 features: the header artefacts (whether a Received path or Message-ID survived, time zones, hop counts), the hist_ and present_ groups, Enron's office words and the R-help list footer. A source model on what was left still names the corpus family 95.8% of the time on val (98.6% before, majority 31.8%), now from HTML size, images, link counts and quoting.

What it shows:

1. **XGBoost does lean on knowing the corpus.** Holding a family out costs it 3.1 to 4.6 points. Kevra lost 1.5 on the same CEAS-08 rows. Neither collapses: XGBoost still scores 94.6% to 96.3% on a corpus it never saw.
2. **Taking out the obvious tells changes nothing.** Source-blind and published inputs lose the same amount on every family, and the intervals overlap. The source is not in a few artefact features. It is in the shape of the mail (HTML or plain text, images, links), which differs between corpora because they come from different years and different kinds of mailbox. No filter on features removes that without removing what the email is.
3. **The time-test failure is not source memory.** XGBoost scores 83.0% on newer mail with every corpus in training and 80.3% source-blind. Holding a corpus out takes 3 to 5 points. The 15-point drop on newer mail is mail that has changed, which the bag of words and counts doesn't carry over. Kevra's 95.5% there is the gap that matters.
4. **gold_cluster jumps from 87.7% to 97.6% with blind inputs, on every blind run.** That split is where every model sent the author's personal mail to transactional. Blind mode drops the recipient-history (hist_) and presence groups among others, and something in what it drops was pulling those rows the wrong way. Which group it is, and whether Kevra's history line does the same to Kevra (84.7% there), is untested. It is the next thing to check before more training on that cluster.

## Bugs found while running it

- Depth-8 trees over 58,509 features needed about 15 GB of GPU histogram memory. Intent and bulk ran out of memory, and source silently stopped after 2 rounds. Depth is now 6, and a run that stops within 5 rounds at majority-class accuracy now fails instead of reporting.
- Numeric zeros were dropped by the sparse conversion, and XGBoost reads unstored entries as missing, so a count of 0 looked like no data. Fixed in `features.numeric_block`. The numbers here are from the fixed run.
- The LLM-generated set has no training rows. A class absent from training started at log(0) and broke the source model. Such classes are now left out of training and their rows reported as unseen (3,934 rows here).

## Intent: full results

58,509 features, 1100 rounds, temperature 1.13.

| split | n | accuracy | majority | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier |
|---|---|---|---|---|---|---|---|---|---|
| train | 216,049 | 100.0% | 35.8% | 1.000 | 100.0% | 0.0% | 0.008 | 0.005 | 0.002 |
| val | 23,402 | 98.5% | 36.7% | 0.869 | 97.2% | 0.0% | 0.001 | 0.003 | 0.023 |
| test_time | 19,173 | 83.0% | 45.3% | 0.362 | 64.4% | 0.2% | 0.122 | 0.128 | 0.299 |
| gold_cluster | 3,022 | 87.7% | 32.4% | 0.819 | 97.4% | 0.0% | 0.085 | 0.090 | 0.148 |
| gold | 390 | 98.2% | 39.5% | 0.866 | 100.0% | 0.0% | 0.019 | 0.015 | 0.030 |

Per intent, recall / precision (support):

| intent | val | test_time | gold_cluster | gold |
|---|---|---|---|---|
| malware_delivery | 86.4% / 92.1% (81) | 7.3% / 86.4% (779) | – | 100.0% / 100.0% (2) |
| credential_phishing | 96.9% / 98.1% (573) | 68.3% / 91.8% (5,161) | 97.4% / 99.3% (151) | 100.0% / 100.0% (9) |
| impersonation | – | 0.0% / – (174) | – | – |
| extortion | 50.0% / 100.0% (2) | 0.0% / – (2) | – | – |
| advance_fee_fraud | 97.8% / 99.8% (647) | 27.8% / 7.0% (18) | 50.0% / 100.0% (2) | 100.0% / 100.0% (3) |
| transactional | 97.4% / 96.3% (1,382) | 98.1% / 99.2% (8,689) | 99.9% / 74.7% (961) | 100.0% / 96.2% (50) |
| marketing | 99.0% / 98.5% (7,057) | 89.5% / 95.0% (3,762) | 100.0% / 96.3% (980) | 99.4% / 98.1% (154) |
| bulk_unsolicited | 99.4% / 98.8% (5,045) | 100.0% / 0.2% (5) | 91.4% / 100.0% (453) | 96.6% / 100.0% (58) |
| cold_outreach | 27.8% / 55.6% (18) | 6.7% / 50.0% (15) | – | 0.0% / – (1) |
| personal_or_work | 98.3% / 98.8% (8,597) | 73.1% / 45.6% (568) | 31.4% / 96.1% (475) | 97.3% / 98.2% (113) |

Top features by gain: `links_count`, `path_origin_asn`, `form_quoted_ratio`, `links_to_sender_domain`, `text:million`, `who_return_path_present`, `text:sum`, `hist_prior_replied_share`, `att_macro_capable`, `form_subject_reply`, `links_min_rank`, `text:account`, `hist_prior_read_share`, `text:your`, `form_exclamations`

## bulk

58,509 features, 1996 rounds, temperature 1.00.

| split | n | accuracy | majority | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier |
|---|---|---|---|---|---|---|---|---|---|
| train | 216,049 | 98.6% | 68.4% | 0.984 | – | 0.0% | 0.028 | 0.028 | 0.027 |
| val | 23,402 | 94.5% | 68.2% | 0.938 | – | 0.0% | 0.004 | 0.004 | 0.080 |
| test_time | 19,173 | 83.8% | 69.5% | 0.823 | – | 0.0% | 0.083 | 0.083 | 0.254 |
| gold_cluster | 3,022 | 98.8% | 50.9% | 0.988 | – | 0.0% | 0.008 | 0.008 | 0.018 |
| gold | 390 | 95.4% | 64.1% | 0.950 | – | 0.0% | 0.018 | 0.018 | 0.067 |

Top features by gain: `links_distinct_domains`, `text:unsubscribe`, `form_exclamations`, `tok:path_origin_asn_org=github,_inc.`, `links_present`, `hist_prior_replied_share`, `text:listinfo`, `who_from_domain_rank`, `links_count`, `who_return_path_present`, `links_unranked_domains`, `text:thanks`, `text:news`, `text:recipient`, `links_to_sender_domain`

## presence

11 features, 171 rounds, temperature 0.70.

| split | n | accuracy | majority | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier |
|---|---|---|---|---|---|---|---|---|---|
| train | 216,049 | 59.6% | 35.8% | 0.167 | 3.8% | 0.6% | 0.065 | 0.137 | 0.560 |
| val | 23,402 | 60.2% | 36.7% | 0.189 | 4.2% | 0.6% | 0.075 | 0.147 | 0.555 |
| test_time | 19,173 | 25.0% | 45.3% | 0.086 | 23.1% | 0.1% | 0.412 | 0.344 | 0.886 |
| gold_cluster | 3,022 | 25.8% | 32.4% | 0.094 | 1.3% | 0.5% | 0.369 | 0.288 | 0.850 |
| gold | 390 | 62.6% | 39.5% | 0.184 | 0.0% | 0.0% | 0.056 | 0.124 | 0.532 |

Per intent, recall / precision (support):

| intent | val | test_time | gold_cluster | gold |
|---|---|---|---|---|
| malware_delivery | 3.7% / 100.0% (81) | 0.0% / – (779) | – | 0.0% / – (2) |
| credential_phishing | 3.3% / 55.9% (573) | 26.4% / 95.3% (5,161) | 1.3% / 50.0% (151) | 0.0% / – (9) |
| impersonation | – | 0.0% / – (174) | – | – |
| extortion | 0.0% / – (2) | 0.0% / – (2) | – | – |
| advance_fee_fraud | 4.6% / 20.4% (647) | 0.0% / – (18) | 0.0% / 0.0% (2) | 0.0% / – (3) |
| transactional | 0.0% / – (1,382) | 0.0% / – (8,689) | 0.0% / – (961) | 0.0% / – (50) |
| marketing | 82.4% / 78.2% (7,057) | 87.6% / 26.6% (3,762) | 76.2% / 35.9% (980) | 92.9% / 69.8% (154) |
| bulk_unsolicited | 0.8% / 60.9% (5,045) | 0.0% / 0.0% (5) | 0.2% / 100.0% (453) | 0.0% / – (58) |
| cold_outreach | 0.0% / – (18) | 0.0% / – (15) | – | 0.0% / – (1) |
| personal_or_work | 95.2% / 52.1% (8,597) | 22.2% / 2.4% (568) | 6.5% / 3.3% (475) | 89.4% / 54.6% (113) |

Top features by gain: `present_recipient`, `present_auth`, `present_who_full`, `present_path`, `present_form`, `present_attachments`, `present_who`, `present_bulk`, `present_date`, `present_message`

## source

58,509 features, 1779 rounds, temperature 1.11. Not in training, so not scored: llmgen (3,934 rows).

| split | n | accuracy | majority | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier |
|---|---|---|---|---|---|---|---|---|---|
| train | 216,049 | 100.0% | 32.9% | 0.997 | – | 0.0% | 0.005 | 0.004 | 0.001 |
| val | 23,402 | 98.6% | 31.8% | 0.882 | – | 0.0% | 0.003 | 0.003 | 0.021 |
| test_time | 15,239 | 95.8% | 81.3% | 0.938 | – | 0.0% | 0.019 | 0.021 | 0.061 |
| gold_cluster | 3,022 | 98.4% | 68.8% | 0.812 | – | 0.0% | 0.013 | 0.012 | 0.019 |
| gold | 390 | 98.2% | 52.6% | 0.960 | – | 0.0% | 0.012 | 0.014 | 0.025 |

Top features by gain: `who_from_present`, `present_recipient`, `hist_prior_from_sender`, `hist_prior_from_domain`, `present_attachments`, `path_private_hops`, `text:2008`, `form_upper_ratio`, `present_date`, `who_from_local_len`, `tok:who_from_domain=d_51bac909b153`, `present_bulk`, `hist_prior_read_share`, `present_form`, `present_auth`

