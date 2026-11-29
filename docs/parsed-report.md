# Parsed data check

Messages read 561,442, rows written 561,442 (parquet holds 561,442), errors 0.

## Per source

| prov_source | n | who | who_full | path | has_links | has_att | auth | dated | y0 | y1 | empty_body | med_chars | stripped | unwrapped | part_err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aura/ceas_08 | 39,154 | 0.98 | 0.0 | 0.0 | 0.68 | 0.0 | 0.0 | 1.0 | 1,998 | 2,020 | 0.0 | 550 | 0.0 | 0 | 0.0 |
| aura/nazario | 1,565 | 0.98 | 0.0 | 0.0 | 0.18 | 0.0 | 0.0 | 1.0 | 2,015 | 2,022 | 0.001 | 683 | 0.0 | 0 | 0.0 |
| aura/nazario_5 | 3,065 | 0.99 | 0.0 | 0.0 | 0.34 | 0.0 | 0.0 | 0.91 | 1,995 | 2,022 | 0.001 | 822 | 0.0 | 0 | 0.0 |
| aura/nigerian_5 | 6,331 | 0.94 | 0.0 | 0.0 | 0.42 | 0.0 | 0.0 | 0.88 | 1,995 | 2,015 | 0.0 | 1,984 | 0.0 | 0 | 0.0 |
| aura/nigerian_fraud | 3,332 | 0.88 | 0.0 | 0.0 | 0.37 | 0.0 | 0.0 | 0.85 | 1,998 | 2,015 | 0.0 | 2,512 | 0.0 | 0 | 0.0 |
| aura/spamassasin | 5,809 | 1.0 | 0.0 | 0.0 | 0.79 | 0.0 | 0.0 | 0.99 | 1,997 | 2,020 | 0.0 | 1,053 | 0.0 | 0 | 0.0 |
| aura/trec_07 | 53,757 | 1.0 | 0.0 | 0.0 | 0.57 | 0.0 | 0.0 | 0.99 | 1,997 | 2,025 | 0.0 | 894 | 0.0 | 0 | 0.0 |
| gmail_a | 102,514 | 1.0 | 1.0 | 0.99 | 0.99 | 0.016 | 0.98 | 1.0 | 2,020 | 2,026 | 0.0 | 2,572 | 0.04 | 0 | 0.0 |
| gmail_b | 22,583 | 1.0 | 1.0 | 1.0 | 0.93 | 0.066 | 0.99 | 1.0 | 2,014 | 2,026 | 0.055 | 1,092 | 0.04 | 0 | 0.0 |
| hf_seven/assassin | 5,805 | 1.0 | 0.0 | 0.0 | 0.79 | 0.0 | 0.0 | 0.78 | 1,997 | 2,020 | 0.0 | 1,051 | 0.0 | 0 | 0.0 |
| hf_seven/ceas-08 | 39,154 | 0.98 | 0.0 | 0.0 | 0.68 | 0.0 | 0.0 | 1.0 | 1,998 | 2,020 | 0.0 | 550 | 0.0 | 0 | 0.0 |
| hf_seven/enron | 29,767 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |  | 0 | 0.0 | 693 | 0.0 | 0 | 0.0 |
| hf_seven/ling | 2,859 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |  | 0 | 0.0 | 2,025 | 0.0 | 0 | 0.0 |
| hf_seven/trec-05 | 55,275 | 1.0 | 0.0 | 0.0 | 0.31 | 0.0 | 0.0 | 0.97 | 1,995 | 2,023 | 0.0 | 650 | 0.0 | 0 | 0.0 |
| hf_seven/trec-06 | 16,400 | 0.98 | 0.0 | 0.0 | 0.39 | 0.0 | 0.0 | 0.94 | 1,995 | 2,019 | 0.0 | 776 | 0.0 | 0 | 0.0 |
| hf_seven/trec-07 | 53,757 | 1.0 | 0.0 | 0.0 | 0.57 | 0.0 | 0.0 | 0.99 | 1,997 | 2,025 | 0.0 | 894 | 0.0 | 0 | 0.0 |
| llmgen/cn_phishing_email_dataset | 3,030 | 0.0 | 0.0 | 0.0 | 0.69 | 0.0 | 0.0 | 0.0 |  | 0 | 0.0 | 556 | 0.0 | 0 | 0.0 |
| llmgen/gpt_phishing_email_dataset | 3,746 | 0.0 | 0.0 | 0.0 | 0.62 | 0.0 | 0.0 | 0.0 |  | 0 | 0.0 | 1,529 | 0.0 | 0 | 0.0 |
| nazario | 12,001 | 0.97 | 0.97 | 1.0 | 0.91 | 0.118 | 0.21 | 1.0 | 2,000 | 2,025 | 0.025 | 834 | 1.0 | 5 | 0.0 |
| spamassassin | 9,349 | 1.0 | 1.0 | 0.97 | 0.86 | 0.02 | 0.0 | 1.0 | 2,000 | 2,015 | 0.003 | 970 | 0.35 | 0 | 0.0 |
| trec05 | 92,189 | 0.99 | 0.99 | 1.0 | 0.55 | 0.036 | 0.0 | 1.0 | 1,996 | 2,023 | 0.075 | 551 | 0.01 | 0 | 0.0 |

## Label families

| prov_source | prov_label_family | n |
|---|---|---|
| aura/ceas_08 | ham | 17,312 |
| aura/ceas_08 | spam_or_phishing | 21,842 |
| aura/nazario | phishing | 1,565 |
| aura/nazario_5 | ham | 1,500 |
| aura/nazario_5 | phishing | 1,565 |
| aura/nigerian_5 | advance_fee | 3,332 |
| aura/nigerian_5 | ham | 2,999 |
| aura/nigerian_fraud | advance_fee | 3,332 |
| aura/spamassasin | ham | 4,091 |
| aura/spamassasin | spam_or_phishing | 1,718 |
| aura/trec_07 | ham | 24,358 |
| aura/trec_07 | spam_or_phishing | 29,399 |
| gmail_a |  | 102,442 |
| gmail_a | gmail_spam | 72 |
| gmail_b |  | 22,569 |
| gmail_b | gmail_spam | 14 |
| hf_seven/assassin | ham | 4,087 |
| hf_seven/assassin | spam_or_phishing | 1,718 |
| hf_seven/ceas-08 | ham | 17,312 |
| hf_seven/ceas-08 | spam_or_phishing | 21,842 |
| hf_seven/enron | ham | 15,791 |
| hf_seven/enron | spam_or_phishing | 13,976 |
| hf_seven/ling | ham | 2,401 |
| hf_seven/ling | spam_or_phishing | 458 |
| hf_seven/trec-05 | ham | 32,329 |
| hf_seven/trec-05 | spam_or_phishing | 22,946 |
| hf_seven/trec-06 | ham | 12,411 |
| hf_seven/trec-06 | spam_or_phishing | 3,989 |
| hf_seven/trec-07 | ham | 24,358 |
| hf_seven/trec-07 | spam_or_phishing | 29,399 |
| llmgen/cn_phishing_email_dataset | ham | 1,010 |
| llmgen/cn_phishing_email_dataset | phishing | 2,020 |
| llmgen/gpt_phishing_email_dataset | ham | 1,269 |
| llmgen/gpt_phishing_email_dataset | phishing | 2,477 |
| nazario | phishing | 12,001 |
| spamassassin | ham | 6,951 |
| spamassassin | spam | 2,398 |
| trec05 | ham | 39,399 |
| trec05 | spam | 52,790 |

## Languages (top 12)

| form_language | n |
|---|---|
| en | 531,057 |
| zh | 5,290 |
|  | 3,716 |
| es | 3,350 |
| ru | 2,271 |
| fr | 1,701 |
| ko | 1,494 |
| ja | 1,482 |
| bn | 1,363 |
| de | 1,233 |
| new | 1,154 |
| it | 793 |

## Signals, share of rows (structured sources only)

| prov_source | rp_differs | reply_differs | lookalike | brand_mismatch | link_mismatch | shortener | list_unsub | esp | preheader | hidden_other | exe | macro | geo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gmail_a | 0.135 | 0.037 | 0.0017 | 0.0359 | 0.109 | 0.026 | 0.791 | 0.752 | 0.594 | 0.399 | 0.0 | 0.0 | 0.98 |
| gmail_b | 0.122 | 0.034 | 0.0054 | 0.0039 | 0.08 | 0.041 | 0.814 | 0.698 | 0.281 | 0.148 | 0.0 | 0.0001 | 1.0 |
| nazario | 0.19 | 0.073 | 0.0544 | 0.1399 | 0.311 | 0.019 | 0.02 | 0.036 | 0.009 | 0.006 | 0.0001 | 0.0003 | 0.99 |
| spamassassin | 0.531 | 0.163 | 0.0266 | 0.0032 | 0.021 | 0.001 | 0.46 | 0.001 | 0.001 | 0.0 | 0.0002 | 0.0001 | 0.83 |
| trec05 | 0.025 | 0.035 | 0.025 | 0.003 | 0.008 | 0.0 | 0.008 | 0.003 | 0.004 | 0.004 | 0.0003 | 0.0144 | 0.69 |

## Filter headers removed (top 15)

| h | n |
|---|---|
| x-keywords | 12,682 |
| status | 12,092 |
| x-status | 11,341 |
| x-uid | 10,935 |
| x-spam-status | 7,133 |
| x-spam-level | 5,494 |
| x-gm-message-state | 4,176 |
| lines | 3,589 |
| content-length | 3,524 |
| x-virus-scanned | 3,462 |
| x-spam-flag | 2,960 |
| x-spam-score | 2,494 |
| x-spam-summary | 2,051 |
| x-spam-checker-version | 804 |
| x-spam-report | 764 |

## Recipient labels (Gmail)

| prov_source | n | unread | starred | important | spam | trash | sent |
|---|---|---|---|---|---|---|---|
| gmail_a | 102,514 | 0.887 | 0.0006 | 0.068 | 0.0007 | 0.0 | 0.018 |
| gmail_b | 22,583 | 0.887 | 0.0001 | 0.034 | 0.0006 | 0.0 | 0.004 |

## Privacy scan

- `msg_body`: 5 rows with an unhashed address, 0 with an IPv4 address. By source: [('aura/ceas_08', 2), ('hf_seven/ceas-08', 2), ('trec05', 1)]

Rows with a leak in any column: 5 (Gmail must be 0; public mail is reported, not failed).


## Result

PASS
