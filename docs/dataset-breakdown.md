# Dataset breakdown

Every dataset we can get, what fields it carries, and the totals. Numbers come from `feature-inventory.md` (measured 24 Nov 2026). Anything not counted yet says so.

## 1. Each dataset and what it has

✓ = has it, ½ = some rows have it, – = missing

| Dataset | Rows | Labels it gives | Body | Subject | Sender | Receiver | Date | Full headers | Attachments | Recipient behaviour | Years |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seven classic sources (HF) | 203,017 | legit / spam-or-phish (merged) | ✓ | ✓ | ½ | ½ | ½ | – | – | – | 1999–2008 |
| Nazario (HF) | 1,565 | phishing | ✓ | ✓ | ✓ | ✓ | ✓ | – | – | – | 2015–2022 |
| Nigerian Fraud (HF) | 3,332 | advance-fee fraud | ✓ | ✓ | ✓ | ½ | ✓ | – | – | – | 2003–2007 |
| Biggest spam/ham/phish | 365,448 | legit / phishing / spam | preprocessed | – | – | – | – | – | – | – | unknown |
| Phishing Email Detection v2.0 | 22,644 emails (+177,356 URLs) | legit / phishing | ✓ | – | – | – | – | – | – | – | unknown |
| LLM-generated phishing | 6,776 | legit / phishing | ✓ | – | – | – | – | – | – | – | recent |
| SpamAssassin raw | 9,349 files (6,951 ham, 2,398 spam), duplicates across the 2002 and 2003 archives not yet removed | ham / spam | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | 2002–2005 |
| Nazario raw mboxes | 12,010 (8,544 from 2005–2007, 3,466 from 2015–2025), CC-BY-4.0 | phishing | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | 2005, 2015–2025 |
| TREC 2005 raw (NIST) | 92,189 (39,399 ham, 52,790 spam). TREC 2007 raw is gone from its old address (404), so its AURA CSV copy is used. | ham / spam | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | 1999–2007 |
| Your Gmail | 102,385 | Gmail's labels + what you did with it | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | last 8 years |

Notes on the ½ cells:

- Seven sources: Enron and Ling (32,626 rows) have no sender, receiver or date. The other five have them on 78–100% of rows.
- Nigerian Fraud: receiver on 60% of rows.
- "Full headers" means the `Received` path, `Reply-To`, `Return-Path`, `List-Unsubscribe` and the rest. The Hugging Face sets kept only sender, receiver and date.

## 2. Which feature groups each dataset can fill

| Dataset | Who sent it | Path it took | What it asks | Pressure | Links | Attachments | Form | Bulk signals | Text | Your interest |
|---|---|---|---|---|---|---|---|---|---|---|
| Seven classic sources | ½ | – | ✓ | ✓ | from text | – | ½ | – | ✓ | – |
| Nazario + Nigerian (HF) | ½ | – | ✓ | ✓ | from text | – | ½ | – | ✓ | – |
| Biggest set | – | – | ✓ | ✓ | damaged | – | length only | – | preprocessed | – |
| v2.0 + LLM-generated | – | – | ✓ | ✓ | from text | – | ½ | – | ✓ | – |
| Raw corpora (SpamAssassin, Nazario, TREC) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – |
| Your Gmail | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

## 3. Totals

| | Rows |
|---|---|
| Public labelled emails, as downloaded | 602,782 |
| Public labelled emails, after removing the Biggest set's duplicates and its overlap with the seven sources | 489,171 |
| Your Gmail | 102,385 |
| **Everything, as downloaded** | **705,167** |
| **Everything, after known duplicates removed** | **591,556** |
| Raw-header corpora | not counted yet, on top of the above |

The 489,171 is an upper bound. The v2.0 set's internal duplicates and any overlap between the smaller sets are not measured yet.

### By what the label says (public sets, as downloaded)

| Label | Rows | From |
|---|---|---|
| Legit | 290,745 | seven sources 108,689 · Biggest 168,455 · v2.0 11,322 · LLM-gen 2,279 |
| Spam or phishing, not separated | 94,328 | seven sources |
| Spam | 154,148 | Biggest |
| Phishing | 60,229 | Biggest 42,845 · v2.0 11,322 · LLM-gen 4,497 · Nazario 1,565 |
| Advance-fee fraud | 3,332 | Nigerian Fraud |
| Malware, impersonation, extortion | 0 labelled | must be found inside the spam and phishing rows |

The Biggest set files 419 letters under phishing, so some of its 42,845 phishing rows are really advance-fee fraud.

### By how much of the email we have

| Kind | Rows | What we can build from it |
|---|---|---|
| Text only (Biggest, v2.0, LLM-gen) | 394,868 | what it asks, pressure, links from text, the text |
| Text + sender, receiver, date (seven sources, Nazario, Nigerian HF) | 207,914 | the above + part of "who sent it" |
| Full email, public (raw corpora) | not counted | everything except your interest |
| Full email + your behaviour (Gmail) | 102,385 | everything |

## 4. What this means

- **Text-based features** (ask, pressure, text) have about 700k rows. Plenty.
- **Header features** (who, path, bulk, attachments) only come from the raw corpora and Gmail. Counting the raw corpora is the next measurement.
- **Interest** only comes from Gmail, and only for one recipient.
- **Modern harmful mail** is thin: Nazario 2015–2025, the LLM-generated set and the 70 Gmail spam. These are held out for testing.
- **Only two of the ten intents come labelled**: phishing and advance-fee fraud. "Legit" lumps personal, transactional and marketing together, "spam" stands in for bulk unsolicited, and cold outreach, malware, impersonation and extortion have zero labels. The classic sets also merge spam and phishing. Relabelling into the ten intents is its own step.
- **Cold outreach comes from the author's mailboxes.** Cold pitches received in the inbox, and the author's own sent cold emails if the export includes the Sent folder (not yet checked). No public set labels it.

## 5. What we train on

The author's mailboxes are the main dataset, since they are the only source with a real recipient. Public sets are added to cover what a personal mailbox lacks, mostly harmful mail and spam, which Gmail deletes after 30 days. A public set is kept only if it adds information about intent that the mailboxes do not.

### Keep

| Dataset | Rows | What it adds |
|---|---|---|
| Author's Gmail | 102,514 with Spam and Trash (export listing, 24 Nov 2026) | interest labels, full headers, modern mail, cold outreach |
| Author's Gmail, Sent folder | 1,840 (inside the 102,385) | the author's own outgoing mail, including cold outreach |
| Author's second Gmail | 22,583 with Spam and Trash (export listing) | a second inbox: 6,514 promotions, 13,621 updates, 1,759 social, 13 spam, 89 sent. Some mail from before 2019. Measured 24 Nov 2026. |
| Nazario raw mboxes | 12,010 | real phishing up to 2025, with headers and attachments |
| SpamAssassin raw | 9,349 files | full headers for ham and spam, likely malware attachments |
| Nigerian Fraud | 3,332 | the only clean advance-fee label |
| Enron (from the seven sources) | 29,767 | real work email for the personal or work intent |
| CEAS-08 (from the seven sources) | 39,154 | spam volume with sender and date |
| TREC 2005 raw | 92,189 | headered ham and spam from NIST, checksum verified |

### Test only

| Dataset | Rows | Why |
|---|---|---|
| LLM-generated phishing | 6,776 | modern phishing the model never trained on |

### Dropped

| Dataset | Why |
|---|---|
| Biggest set | preprocessed text, no headers, 23% duplicates, 29k overlap with the seven sources. The model would learn its style instead of intent. |
| Phishing Email Detection v2.0 | exactly equal classes (resampled), mostly URLs rather than emails, unknown provenance |
| Nazario (Hugging Face copy) | the raw mboxes hold the same mail with headers, and run three years later |
| TREC and SpamAssassin rows inside the seven sources | the same corpora as the raw downloads, minus headers |
| TREC-06, TREC-07, Ling (from the seven sources) | kept out unless the raw TREC download fails. Ling is small and header-less. |

Before the mailboxes and raw corpora are counted, the kept public data comes to 72,253 labelled rows plus the 102,385 Gmail messages. The raw corpora and other mailboxes add to that.

### Gaps that remain

- Malware, impersonation and extortion have no labels anywhere. They are found by relabelling the spam and phishing in the Nazario mboxes, SpamAssassin spam and the author's mailboxes.
- Interest comes from the author alone. Other mailboxes the author owns widen the mail but not the set of recipients.
- One labeler. Clef labels every email alone. There is no second model to measure label agreement against, so label quality rests on the author's hand-checked gold set.

## 6. Parsed (24 Nov 2026)

Every source went through the parser on the VM (`parser.md`): 561,442 messages in, 561,442 rows out, 0 errors. The aggregate report is `parsed-report.md`. It holds counts and shares only, never message content.

- **Gmail:** 102,514 and 22,583 rows, every one with full headers. 72 and 14 sit in Spam. The privacy scan found no unhashed address or IP in any Gmail row.
- **AURA repeats the Hugging Face copies.** AURA's CEAS-08 (39,154), TREC 2007 (53,757) and SpamAssassin (5,809) match the seven-sources counts row for row. Deduplication keeps one copy. Where a raw corpus exists (SpamAssassin, TREC 2005), the raw rows win, since they carry headers.
- **Modern harmful mail with headers:** Nazario raw, 12,001 phishing messages from 2000 to 2025, 12% with attachments.
- **Filter verdicts were present** in Nazario (every message) and SpamAssassin (35%), and were removed before any feature was computed.
- **Five public rows still hold an address** the scrubbing missed. They are public already, and the count is in the report.

## 7. Deduplicated and split (24 Nov 2026)

`splits.md` has the rules and `splits-report.md` the full numbers. Of 561,442 parsed rows, 365,892 are kept:

- 185,647 exact duplicates, mostly AURA's and Hugging Face's copies of each other and of the raw corpora
- 8,640 copies of the same email in another dataset's version (for example 5,792 HF TREC-05 rows that are raw TREC 2005 messages, kept from the raw side with headers)
- 1,121 empty, 121 Gmail drafts, 21 whole mailboxes in one cell

| Split | Rows |
|---|---|
| train | 296,604 |
| val | 31,985 |
| test_time | 29,692 |
| gold (to hand-label) | 500 |
| gold_cluster | 7,111 |

Only 5 kept rows have exact copies whose source labels disagree on ham against spam. 263k of the kept rows are alone in their cluster. The biggest clusters are Gmail newsletter templates (up to 1,407 rows) and one CEAS campaign (1,406).
