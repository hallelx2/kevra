# Feature inventory

What the data holds, field by field, so the feature engineering starts from what exists rather than from what a spam filter is assumed to see. All counts were measured on 24 November 2026 from the Hugging Face parquet exports, the raw corpora's download pages and the Gmail API.

## 1. The task, in one paragraph

The model decides what to do with an email: inbox, promotions or digest, warn, quarantine or block. It reaches that by judging two things that are kept apart:

- **Sender intent**, a property of the email, the same for every recipient.
- **Recipient interest**, a property of the person, different for each recipient.

Bulk mail is not spam by default. A newsletter someone signed up for is bulk, harmless and wanted. Blocking is reserved for harmful intent. Unwanted but harmless mail is only moved down. The message text is one input among several.

Cold outreach is the case the project is built around (see `framing.md`). It is unsolicited but sent one to one, and it is not harmful, so it is never blocked. Whether it reaches the inbox depends on the recipient's interest.

### Intent labels

| Intent | Harmful | Examples |
|---|---|---|
| Personal or work | no | a colleague, a friend |
| Cold outreach | no | one person writing to a stranger with a real offer: a job pitch, a sales intro, a collaboration ask |
| Transactional | no | receipts, one-time codes, account alerts |
| Marketing | no | newsletters, promotions, launch announcements |
| Bulk unsolicited | no (unwanted, not dangerous) | classic spam, sent to many at once |
| Credential phishing | yes | "verify your account", fake bank or retailer login |
| Advance-fee fraud | yes | 419 letters, "claim your funds" |
| Malware delivery | yes | "open the attached invoice" |
| Impersonation | yes | fake CEO, fake supplier asking for a payment change |
| Extortion | yes | "pay or we publish" |

### Interest labels

Wanted, neutral, unwanted. Only a real mailbox can supply these (section 4).

## 2. The sources

### 2.1 Volume sources: body text, few or no headers

**Seven classic sources, unified** ([puyang2025/seven-phishing-email-datasets](https://hf.co/datasets/puyang2025/seven-phishing-email-datasets)). Columns: `text`, `subject`, `label`, `sender`, `receiver`, `date`, `urls`, `dataset_name`. Label 1 means spam or phishing. The sources do not separate the two.

| Source | Legit | Spam/phish | Total | Subject | Sender | Receiver | Date | Median year |
|---|---|---|---|---|---|---|---|---|
| TREC-05 | 32,329 | 22,946 | 55,275 | 98% | 100% | 97% | 97% | 2001 |
| TREC-07 | 24,358 | 29,399 | 53,757 | 99% | 100% | 99% | 100% | 2007 |
| CEAS-08 | 17,312 | 21,842 | 39,154 | 100% | 100% | 99% | 100% | 2008 |
| Enron | 15,791 | 13,976 | 29,767 | 99% | none | none | none | none |
| TREC-06 | 12,411 | 3,989 | 16,400 | 98% | 98% | 97% | 97% | 1999 |
| SpamAssassin | 4,087 | 1,718 | 5,805 | 100% | 100% | 96% | 78% | 2002 |
| Ling | 2,401 | 458 | 2,859 | 98% | none | none | none | none |
| **Total** | **108,689** | **94,328** | **203,017** | | | | | |

Only 9 rows are exact duplicates. `urls` is a yes/no flag for "the body contains a link", not the links themselves. Some dates are impossible (1889, 2100, 2102) and are treated as missing outside 1995–2026.

**Nazario and Nigerian Fraud** ([AURA mirror](https://hf.co/datasets/kudzaiprichard/aura-phishing-email-corpus), byte-identical to the Zenodo record). Columns: `sender`, `receiver`, `date`, `subject`, `body`, `urls`, `label`.

| Source | Rows | Intent | Sender | Receiver | Date | Years |
|---|---|---|---|---|---|---|
| Nazario | 1,565 | phishing | 100% | 94% | 100% | 2015–2022 |
| Nigerian Fraud | 3,332 | advance-fee | 90% | 60% | 86% | mostly 2003–2007 |

One Nazario row is a whole mailbox (4.6 million characters, many emails in one cell). It is split into its messages or dropped. Some Nazario bodies carry their raw headers inline, including the receiving server's spam score (section 5).

**The Biggest Spam Ham Phish set** ([locuoco](https://hf.co/datasets/locuoco/the-biggest-spam-ham-phish-email-dataset-300000)). Columns: `label`, `text` only.

| Label | Meaning (read from samples, the card does not say) | Rows |
|---|---|---|
| 0 | legit | 168,455 |
| 1 | phishing, including 419 letters | 42,845 |
| 2 | spam | 154,148 |
| | **Total** | **365,448** |

Only 280,949 texts are distinct (23% exact duplicates), and 29,112 of those also appear in the seven sources. The text was preprocessed upstream: lowercased, punctuation removed, numbers replaced by the token `escapenumber`.

**Phishing Email Detection v2.0** ([cybersectony](https://hf.co/datasets/cybersectony/PhishingEmailDetectionv2.0)). Columns: `content`, `label`. 200,000 rows, of which 22,644 are emails (11,322 legit, 11,322 phishing) and 177,356 are URLs. The exactly equal classes suggest resampling. Internal duplicates are not yet measured.

**LLM-generated phishing** ([Dizzzy0x00](https://hf.co/datasets/Dizzzy0x00/LLMGen-Phishing-Email-Dataset)). Columns: `content`, `label`. 2,279 legit, 4,497 phishing. None of its texts appear in the seven sources. Reserved for testing.

### 2.2 Header sources: the full message, as delivered

| Source | What it has | Years | Status on 24 Nov 2026 |
|---|---|---|---|
| [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/) | raw RFC 822 messages, 9 archives (easy ham, hard ham, spam) | 2002–2005 | live |
| [Nazario phishing mailboxes](https://monkey.org/~jose/phishing/) | raw mbox files | 2005, 2015–2025 | live, three years newer than the Hugging Face copy |
| TREC 2005–2007 public corpora | raw messages | 1999–2007 | page moved to cormack.uwaterloo.ca, download link not confirmed |

### 2.3 A real mailbox: Gmail

Measured on the author's account through the Gmail API:

| | Count |
|---|---|
| All messages | 102,385 |
| Inbox | 100,233 |
| Promotions (overlaps the inbox) | 16,317 |
| Spam | 70 |
| Oldest message | under 8 years |

Spam is scarce because Gmail deletes it after 30 days. A daily job that saves the Spam folder turns this into a growing modern spam set.

A single spam message, inspected for its header names, carried: `Delivered-To`, two `Received` hops, `X-Received`, `ARC-Seal`, `ARC-Message-Signature`, `ARC-Authentication-Results`, `Return-Path`, `Received-SPF`, `Authentication-Results`, two `DKIM-Signature`, `List-Unsubscribe`, `List-Unsubscribe-Post`, `Precedence`, `From`, `To`, `Reply-To`, `Subject`, `Message-ID`, `Date`, `MIME-Version`, `Content-Type`, `Feedback-ID` and an Amazon SES sending ID. SPF, DKIM and DMARC all passed. Authentication alone would not have caught it.

This mailbox holds other people's addresses and private correspondence. It is processed on the laptop and on the project's own Google Cloud VM, which is deleted when the data work is done (`training-plan.md` section 9). Addresses, non-public domains and IPs are hashed by the parser before anything goes to a labeler or a training run (`parser.md`), and the data is never published. The model, code and results are what get published.

## 3. Feature groups

What each group tells the model about intent, which raw fields feed it, and what can be built from them. "Coverage" names the sources that can fill it.

### Who: is the sender who they claim to be?

Raw: `From` (display name and address), `Sender`, `Return-Path`, `Reply-To`, `Message-ID`.

- display name names a brand or person, address domain does not match it
- `From` domain differs from `Return-Path` domain
- `Reply-To` sends replies somewhere other than `From`
- `Message-ID` domain differs from `From` domain
- free-mail address claiming to be a company
- lookalike domain (edit distance or homoglyphs against known brands)
- first message ever seen from this sender or domain

Coverage: Gmail, SpamAssassin, Nazario raw, TREC raw. `sender` only in the seven sources and AURA.

### Path: where did it actually come from?

Raw: every `Received` line, `Date`.

- number of hops
- originating IP, its country and network operator
- time between hops, hops out of order
- claimed timezone in `Date` against the origin
- hour and weekday sent

Coverage: Gmail and the raw corpora only.

### Ask: what does it want the reader to do?

Raw: subject and body.

- click a link, reply, pay or change payment details, open an attachment, enter a password, call a number, do nothing (informational)

These are read from the text. Clef answers them as one closed-choice question per email.

Coverage: every source.

### Pressure: how does it push?

Raw: subject and body.

- urgency ("within 24 hours"), threat ("your account will be closed"), reward ("you have won"), secrecy ("keep this confidential"), borrowed authority ("from the CEO", "from your bank")

Scored on a scale per dimension by Clef.

Coverage: every source.

### Links: where do the links really go?

Raw: body, HTML `href` attributes.

- number of links
- visible link text names one domain, the target is another
- URL shorteners, raw-IP links, unusual ports
- lookalike or newly seen domains
- link domain against sender domain

Coverage: every source with a body. The Hugging Face `urls` column is only a flag, so the links are extracted from the text. The preprocessed Biggest set has lost link punctuation (`http www pislemer net`), so only partial recovery is possible there.

### Attachments: what is attached?

Raw: MIME parts.

- count, declared and real file types, double extensions (`invoice.pdf.exe`), macro-capable documents, archives

Coverage: Gmail and the raw corpora.

### Form: how is the message built?

Raw: MIME structure, body.

- plain text, HTML or both, HTML-to-text ratio
- hidden text, tiny fonts, text in images only
- length, language, character set

Coverage: structure in Gmail and the raw corpora, length and language everywhere.

### Bulk: is it sent at scale?

Raw: `List-Unsubscribe`, `List-Id`, `Precedence`, sending-service headers (`X-SES-Outgoing`, `Feedback-ID`, Mailchimp and similar).

- mailing-list headers present
- known bulk-sending service

A sending pattern, never a verdict. Bulk plus wanted goes to the inbox.

Coverage: Gmail and the raw corpora.

### Message: the text itself

Raw: subject and body, embedded for the model. Present everywhere, in raw form except the Biggest set.

### Recipient and sender: does this person want it?

Raw: Gmail labels and threads. The API exposes labels and threads, not opens.

- `UNREAD`, `STARRED`, `IMPORTANT`
- the recipient replied (their own sent message in the thread)
- a filter or user label applies to this sender
- the recipient's history with the sender: share of their past messages read, replied to, left unread
- rescued from Spam, or reported as spam (the strongest labels)

Coverage: Gmail only. No public dataset has a recipient.

### Authentication (held back)

Raw `Authentication-Results`, `Received-SPF` and ARC headers are stored but not used for now. Most of the older data predates SPF, DKIM and DMARC being common, so a model trained on it would learn that missing authentication means spam, which fails on current mail.

### Presence flags and provenance

Every row records which groups it has, and its source, original label, date, content hash and near-duplicate cluster. The presence flags let one model decide with whatever a row carries, so a body-only Enron email and a fully-headered Gmail message go through the same model.

## 4. Coverage at a glance

| Source | Who | Path | Ask | Pressure | Links | Attach | Form | Bulk | Message | Recipient |
|---|---|---|---|---|---|---|---|---|---|---|
| Seven sources (HF) | partial | no | yes | yes | from text | no | partial | no | yes | no |
| Nazario, Nigerian (HF) | partial | no | yes | yes | from text | no | partial | no | yes | no |
| Biggest set | no | no | yes | yes | degraded | no | length only | no | preprocessed | no |
| v2.0 emails, LLM-generated | no | no | yes | yes | from text | no | partial | no | yes | no |
| SpamAssassin, Nazario, TREC (raw) | yes | yes | yes | yes | yes | yes | yes | yes | yes | no |
| Gmail | yes | yes | yes | yes | yes | yes | yes | yes | yes | **yes** |

## 5. Traps found in the data

- **Filter verdicts stamped into headers.** A Nazario message carried its receiving server's `X-Spam-Summary` with a Bayesian score, and SpamAssassin messages carry `X-Spam-*`. These are another system's answers. Rule: keep headers written by the sender or relays, strip anything the recipient's filter added (`X-Spam-*`, `X-Spam-Summary`, `X-Bogosity`, `X-Virus-*`, `X-IronPort-Anti-Spam-*`, any score or verdict).
- **Style that gives the source away.** The Biggest set's preprocessed text looks nothing like raw email. Mixed in naively, a model can learn "lowercase without punctuation" instead of spam. All text gets the same normalisation for matching, and the preprocessed flag is tested as a predictor on its own.
- **Missing fields that line up with labels.** Enron and Ling have no headers. If header-less rows lean one way, "no headers" becomes a shortcut. Each presence flag is tested alone against the label.
- **Duplicates across sets.** 29,112 of the Biggest set's texts also sit in the seven sources. Spam campaigns send near-identical variants. Exact duplicates are merged and near-duplicates clustered, and a cluster never straddles training and testing.
- **Age.** Most labelled data is from 1999–2008. Nazario 2015–2025, the LLM-generated set and recent Gmail are the only modern mail, so they are held out to measure what the model does on mail it was not trained on.
- **Gmail's labels are Gmail's opinion.** Training only on them teaches the model to copy Gmail. A hand-checked sample and the recipient's own corrections are the trusted labels.

## 6. From features to the model

The decision model receives, per email, one shared context (the structured features written out, the message, and the recipient's history with the sender where it exists) and a batch of typed questions:

- What does the sender intend? (pick one of the intents)
- Is this sent in bulk? (yes or no)
- Would this person want it? (wanted, neutral, unwanted)
- What should happen to it? (inbox, promotions, warn, quarantine, block)

Each answer comes back with a calibrated probability. Training rewards good actions and penalises bad ones, with blocking wanted mail the most expensive mistake.

The baselines get the same features in the form they take: XGBoost on the structured features, a fine-tuned small transformer on the text, and a general LLM given everything. All are scored on the same held-out sets: harmful mail caught, wanted mail wrongly blocked, calibration, latency, and cost per thousand emails.
