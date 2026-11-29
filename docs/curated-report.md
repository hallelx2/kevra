................................................                         [100%]
48 passed in 10.25s
# Curated dataset

262,036 rows: the rows in `/home/hallelx2/data/labels/labels.parquet` marked use=true, joined to every dataset column. Label columns start with `label_`. Rows Clef was unsure of and sent mail with no intent are left out.


## Rows per intent and split

| intent | gold | gold_cluster | test_time | train | val | total |
|---|---|---|---|---|---|---|
| personal_or_work | 113 | 475 | 568 | 77,371 | 8,597 | 87,124 |
| marketing | 154 | 980 | 3,762 | 67,209 | 7,057 | 79,162 |
| bulk_unsolicited | 58 | 453 | 5 | 46,451 | 5,045 | 52,012 |
| transactional | 50 | 961 | 8,689 | 13,295 | 1,382 | 24,377 |
| credential_phishing | 9 | 151 | 5,161 | 5,166 | 573 | 11,060 |
| advance_fee_fraud | 3 | 2 | 18 | 5,401 | 647 | 6,071 |
| malware_delivery | 2 | 0 | 779 | 873 | 81 | 1,735 |
| cold_outreach | 1 | 0 | 15 | 265 | 18 | 299 |
| impersonation | 0 | 0 | 174 | 4 | 0 | 178 |
| extortion | 0 | 0 | 2 | 14 | 2 | 18 |

## By label source

| label_source | split | n |
|---|---|---|
| clef | gold | 378 |
| clef | gold_cluster | 2,578 |
| clef | test_time | 18,732 |
| clef | train | 212,298 |
| clef | val | 23,054 |
| rule_conversation | gold | 12 |
| rule_conversation | gold_cluster | 444 |
| rule_conversation | test_time | 441 |
| rule_conversation | train | 3,751 |
| rule_conversation | val | 348 |

## Too small to learn (under 50 train rows)

- impersonation: 4
- extortion: 14

