# Dedup and splits check

Parsed 561,442. Index 561,442 (0 parsed rows missing). Kept 365,892, materialised 365,892 (365,892 distinct).

Clusters in more than one of train / val / test: 0. Exact texts in more than one: 0.

Rows held out by time but outside test: 0 public, 0 Gmail.


## Drops

| source | drop_reason | n |
|---|---|---|
| aura/ceas_08 | copy_of_other_dataset | 3 |
| aura/ceas_08 | exact_duplicate | 39,148 |
| aura/nazario | copy_of_other_dataset | 432 |
| aura/nazario | exact_duplicate | 428 |
| aura/nazario_5 | copy_of_other_dataset | 50 |
| aura/nazario_5 | exact_duplicate | 2,993 |
| aura/nazario_5 | multi_message | 2 |
| aura/nigerian_5 | copy_of_other_dataset | 93 |
| aura/nigerian_5 | exact_duplicate | 3,067 |
| aura/nigerian_fraud | exact_duplicate | 3,331 |
| aura/spamassasin | copy_of_other_dataset | 28 |
| aura/spamassasin | exact_duplicate | 5,775 |
| aura/trec_07 | copy_of_other_dataset | 9 |
| aura/trec_07 | exact_duplicate | 53,730 |
| gmail_a | draft | 101 |
| gmail_a | empty | 5 |
| gmail_a | multi_message | 1 |
| gmail_b | draft | 20 |
| gmail_b | empty | 3 |
| gmail_b | multi_message | 1 |
| hf_seven/assassin | copy_of_other_dataset | 1,074 |
| hf_seven/assassin | exact_duplicate | 2,727 |
| hf_seven/ceas-08 | exact_duplicate | 3,626 |
| hf_seven/enron | copy_of_other_dataset | 1,087 |
| hf_seven/enron | empty | 1 |
| hf_seven/enron | exact_duplicate | 1,675 |
| hf_seven/ling | exact_duplicate | 3 |
| hf_seven/trec-05 | copy_of_other_dataset | 5,792 |
| hf_seven/trec-05 | exact_duplicate | 38,391 |
| hf_seven/trec-06 | copy_of_other_dataset | 24 |
| hf_seven/trec-06 | exact_duplicate | 87 |
| hf_seven/trec-07 | copy_of_other_dataset | 22 |
| hf_seven/trec-07 | exact_duplicate | 515 |
| nazario | empty | 53 |
| nazario | exact_duplicate | 2,737 |
| nazario | multi_message | 1 |
| spamassassin | exact_duplicate | 3,226 |
| spamassassin | multi_message | 4 |
| trec05 | copy_of_other_dataset | 26 |
| trec05 | empty | 1,059 |
| trec05 | exact_duplicate | 24,188 |
| trec05 | multi_message | 12 |

## Splits by family

| family | kept | train | val | test_time | gold | gold_cluster |
|---|---|---|---|---|---|---|
| gmail | 124,966 | 92,060 | 9,500 | 19,091 | 250 | 4,065 |
| trec05 | 77,996 | 69,833 | 7,700 | 0 | 87 | 376 |
| trec07 | 53,238 | 47,259 | 4,930 | 0 | 55 | 994 |
| ceas08 | 35,531 | 30,672 | 3,392 | 0 | 35 | 1,432 |
| enron | 27,004 | 24,193 | 2,714 | 0 | 29 | 68 |
| trec06 | 16,289 | 14,613 | 1,630 | 0 | 20 | 26 |
| nazario | 9,915 | 5,309 | 623 | 3,825 | 12 | 146 |
| spamassassin | 8,129 | 7,261 | 856 | 0 | 8 | 4 |
| llmgen | 6,776 | 0 | 0 | 6,776 | 0 | 0 |
| nigerian | 3,171 | 2,823 | 346 | 0 | 2 | 0 |
| ling | 2,856 | 2,563 | 291 | 0 | 2 | 0 |
| aura_mixed_ham | 21 | 18 | 3 | 0 | 0 | 0 |

## Splits by label family

| split | label_family | n |
|---|---|---|
| gold |  | 250 |
| gold | advance_fee | 2 |
| gold | ham | 130 |
| gold | phishing | 12 |
| gold | spam | 29 |
| gold | spam_or_phishing | 77 |
| gold_cluster |  | 4,065 |
| gold_cluster | ham | 219 |
| gold_cluster | phishing | 146 |
| gold_cluster | spam | 140 |
| gold_cluster | spam_or_phishing | 2,541 |
| test_time |  | 19,005 |
| test_time | gmail_spam | 86 |
| test_time | ham | 2,279 |
| test_time | phishing | 8,322 |
| train |  | 92,060 |
| train | advance_fee | 2,823 |
| train | ham | 105,544 |
| train | phishing | 5,309 |
| train | spam | 29,091 |
| train | spam_or_phishing | 61,777 |
| val |  | 9,500 |
| val | advance_fee | 346 |
| val | ham | 11,541 |
| val | phishing | 623 |
| val | spam | 3,242 |
| val | spam_or_phishing | 6,733 |

## Clusters

| size | clusters | rows |
|---|---|---|
| 1 | 262,512 | 262,512 |
| 2-5 | 24,152 | 56,405 |
| 6-50 | 1,831 | 22,023 |
| 51-500 | 138 | 16,606 |
| >500 | 8 | 8,346 |

Largest clusters (sources only):

| cluster_size | sources | split |
|---|---|---|
| 1,525 | ['gmail_a'] | test_time |
| 1,406 | ['hf_seven/ceas-08'] | gold_cluster |
| 1,106 | ['gmail_a'] | gold_cluster |
| 1,036 | ['gmail_b'] | test_time |
| 966 | ['gmail_a', 'gmail_b'] | test_time |
| 848 | ['gmail_a'] | test_time |
| 737 | ['gmail_a'] | test_time |
| 722 | ['gmail_a'] | test_time |
| 439 | ['gmail_a', 'gmail_b'] | gold_cluster |
| 426 | ['gmail_a'] | gold_cluster |

Kept rows whose exact copies carry conflicting source labels: 5.


## Leakage audit

4,982 test rows sampled (long enough for MinHash). 0 have a near-duplicate (estimated Jaccard >= 0.7) in train or val: 0.000%.


## Result

PASS
