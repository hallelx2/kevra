# Public corpora and reference files

Each reader in `mailrow/sources.py` looks for its corpus at a fixed place under `$MAILROW_RAW`. A missing corpus is skipped, so the pipeline runs on any subset.

| Corpus | Where it goes | Source |
|---|---|---|
| SpamAssassin public corpus | `spamassassin/x/<archive folder>/` (each archive's folder of message files) | [spamassassin.apache.org/old/publiccorpus](https://spamassassin.apache.org/old/publiccorpus/) |
| TREC 2005 public spam corpus | `trec05/trec05p-1/full/index` and its `data/` tree | the TREC 2005 Spam Track public corpus (NIST, Gordon Cormack), checksum verified |
| Nazario phishing mailboxes | `nazario/phishing*`, `nazario/private-phishing*` or `nazario/*.mbox` | [monkey.org/~jose/phishing](https://monkey.org/~jose/phishing/), CC-BY-4.0 |
| Seven classic sources (Enron, CEAS-08, TREC 2006 and 2007, Ling, …) | `hf_seven/*.parquet` | [puyang2025/seven-phishing-email-datasets](https://hf.co/datasets/puyang2025/seven-phishing-email-datasets) |
| AURA (Nazario 2015–2022, Nigerian Fraud, CEAS-08 copies) | `hf_aura/*.csv` | [kudzaiprichard/aura-phishing-email-corpus](https://hf.co/datasets/kudzaiprichard/aura-phishing-email-corpus) |
| LLM-generated phishing (test only) | `hf_llmgen/*.csv` | [Dizzzy0x00/LLMGen-Phishing-Email-Dataset](https://hf.co/datasets/Dizzzy0x00/LLMGen-Phishing-Email-Dataset) |

The copies overlap (AURA repeats the Hugging Face sets row for row, and the HF sets repeat the raw corpora without headers). `mailrow.dedup` keeps one copy and prefers the raw version with headers, so downloading all of them is correct.

Sets left out on purpose, with the reasons, are in `docs/dataset-breakdown.md`: the "Biggest spam/ham/phish" set (preprocessed text that teaches style, not intent) and Phishing Email Detection v2.0 (resampled classes, mostly URLs).

## Reference files, under `$MAILROW_REF`

| File | Gives | Source |
|---|---|---|
| `top-1m.csv` | domain popularity rank, and which domains stay readable after hashing | [Tranco](https://tranco-list.eu/) |
| `dbip-country.mmdb`, `dbip-asn.mmdb` | country and network of the origin IP | DB-IP Lite, CC-BY-4.0 (credit it) |
| `lid.176.ftz` | language | fastText language identification |

Each is optional. Without one, its features come out empty and the tests still pass. All are 2026 snapshots applied to mail from 1999 onwards, which makes a domain's rank or an IP's country anachronistic on old mail.
