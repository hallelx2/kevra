# Clef labelling report

Run 25 Nov 2026 on the VM (`mailrow/label.py`, `labeler-cost.md` sections 8 to 10). Aggregates only, no message content.

Clef labelled 358,968 of the 358,968 rows sent to it (0 failed after retries). Model @cf/cloudflare/clef. 567,665,780 input tokens, about $136.24.

Sent to the author: 104,056 rows (28.4%): Clef answers that are unclear or whose top option is under 0.6 probability, the conversation sample, and the author's sent mail. Separately, 3,695 where Clef and the source label disagree on harm.


## What is used

| status | n |
|---|---|
| used | 262,036 |
| clef_unsure | 101,928 |
| no_intent | 1,928 |

## Used rows by intent

| intent | used | labelled | share_used |
|---|---|---|---|
| personal_or_work | 87,124 | 99,753 | 0.873 |
| marketing | 79,162 | 97,958 | 0.808 |
| bulk_unsolicited | 52,012 | 80,575 | 0.646 |
| transactional | 24,377 | 41,220 | 0.591 |
| credential_phishing | 11,060 | 23,263 | 0.475 |
| advance_fee_fraud | 6,071 | 7,630 | 0.796 |
| malware_delivery | 1,735 | 6,113 | 0.284 |
| cold_outreach | 299 | 2,014 | 0.148 |
| impersonation | 178 | 282 | 0.631 |
| extortion | 18 | 158 | 0.114 |
| unclear | 0 | 4,998 | 0.0 |

## Used rows by split

| split | used | labelled |
|---|---|---|
| gold | 390 | 500 |
| gold_cluster | 3,022 | 7,111 |
| test_time | 19,173 | 29,692 |
| train | 216,049 | 296,604 |
| val | 23,402 | 31,985 |

## Where each label comes from

| group | label_source | n | to_author |
|---|---|---|---|
| clef | clef | 118,042 | 29,821 |
| conversation | rule_conversation | 4,996 | 200 |
| public | clef | 240,926 | 72,107 |
| sent | author | 1,928 | 1,928 |

## Intents (Clef)

| intent | n | mean_conf | review_share |
|---|---|---|---|
| marketing | 97,958 | 0.609 | 0.192 |
| personal_or_work | 94,757 | 0.707 | 0.133 |
| bulk_unsolicited | 80,575 | 0.455 | 0.354 |
| transactional | 41,220 | 0.394 | 0.409 |
| credential_phishing | 23,263 | 0.396 | 0.525 |
| advance_fee_fraud | 7,630 | 0.677 | 0.204 |
| malware_delivery | 6,113 | 0.267 | 0.716 |
| unclear | 4,998 | 0.12 | 1.0 |
| cold_outreach | 2,014 | 0.236 | 0.852 |
| impersonation | 282 | 0.517 | 0.369 |
| extortion | 158 | 0.193 | 0.886 |

## Intent by source label

| label_family | advance_fee_fraud | bulk_unsolicited | cold_outreach | credential_phishing | extortion | impersonation | malware_delivery | marketing | personal_or_work | transactional | unclear |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | 46 | 1,789 | 533 | 3,527 | 0 | 1 | 61 | 75,178 | 349 | 36,474 | 1 |
| advance_fee | 3,075 | 52 | 18 | 12 | 0 | 2 | 2 | 0 | 3 | 5 | 2 |
| gmail_spam | 0 | 2 | 9 | 2 | 0 | 0 | 0 | 70 | 0 | 0 | 0 |
| ham | 27 | 692 | 879 | 1,040 | 7 | 80 | 1,875 | 17,819 | 92,869 | 3,924 | 501 |
| phishing | 112 | 165 | 12 | 11,905 | 6 | 191 | 1,602 | 62 | 31 | 318 | 8 |
| spam | 1,895 | 22,917 | 177 | 3,268 | 31 | 3 | 1,051 | 1,948 | 357 | 38 | 817 |
| spam_or_phishing | 2,475 | 54,958 | 386 | 3,509 | 114 | 5 | 1,522 | 2,881 | 1,148 | 461 | 3,669 |

## By split

| split | n | review_share |
|---|---|---|
| gold | 500 | 0.22 |
| gold_cluster | 7,111 | 0.578 |
| test_time | 29,692 | 0.355 |
| train | 296,604 | 0.272 |
| val | 31,985 | 0.269 |

## Bulk

| intent | mean_bulk_p |
|---|---|
| bulk_unsolicited | 0.838 |
| marketing | 0.833 |
| advance_fee_fraud | 0.592 |
| extortion | 0.444 |
| unclear | 0.436 |
| credential_phishing | 0.431 |
| malware_delivery | 0.388 |
| personal_or_work | 0.369 |
| cold_outreach | 0.331 |
| transactional | 0.155 |
| impersonation | 0.108 |
