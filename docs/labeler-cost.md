# Labeler: Clef on Cloudflare Workers AI

What Clef is, what labelling with it costs, and what a test run on real public emails showed. Measured 24 Nov 2026 on the project's Cloudflare account (cfmove).

## 1. What Clef is

Clef is Cloudflare's family of decision models. It uses the same format as Jev: you send a state and typed questions (Choice, Noul, Score), and you get back a probability for every option. It doesn't generate text, so output tokens are 0 and only input is billed.

| Model | Size | Built on | Context | Price per M input tokens |
|---|---|---|---|---|
| `@cf/cloudflare/clef` | 27B | Qwen3.8-27B | 65,536 | $0.24 |
| `@cf/cloudflare/clef-omni` | 30B MoE, 3B active | not stated | 65,536 | $0.15 |
| `@cf/cloudflare/clef-flash` | 9B | Qwen3.5-9B | 24,576 | $0.038 |
| Jev (TypeSafe), for comparison | not stated | not stated | not stated | $0.042, not on Workers AI |

Prices come from the Workers AI model catalogue API.

Clef and Clef-flash weights are public on Hugging Face under Apache 2.0 ([Cloudflare/clef](https://hf.co/Cloudflare/clef), [Cloudflare/clef-flash](https://hf.co/Cloudflare/clef-flash)). Each model is a Qwen backbone plus a small "joint schema head" that scores every option of every question in one forward pass.

Cloudflare's own model card puts Clef ahead of Jev on PhishNChips, a phishing benchmark: Clef 79.6%, Clef-flash 75.0%, Jev 62.5%. These are Cloudflare's numbers, not ours.

## 2. What one email costs

The request is the codebook turned into two questions:

- an 11-way intent Choice (the ten intents plus unclear), with each intent's definition as its criteria
- a bulk Noul

Measured on 50 real public emails per model (10 each from CEAS-08, Nigerian Fraud, SpamAssassin, Nazario and TREC 2007), with bodies cut at 8,000 characters:

| | Clef-flash | Clef |
|---|---|---|
| Fixed cost of the questions | 1,021 tokens | 1,021 tokens |
| Text | 3.57 characters per token | same |
| Mean input per email | 1,572 tokens | 1,572 tokens |
| Median input per email | 1,399 tokens | 1,399 tokens |
| Output tokens | 0 | 0 |
| Mean time per call (6 at once) | 2.6 s | 2.8 s |

The questions make up about two-thirds of each request, so where the body is cut matters little. Across the downloaded rows, the average is 1,477 tokens with a 4,000-character cap and 1,533 with a 16,000-character cap.

Our earlier Jev estimate in `training-plan.md` assumed 800 tokens per email. That left out the questions. The real figure is about 1,550.

Gmail rows will carry extracted header features as well as the text. They are estimated at 1,900 tokens per email, an assumption until the exporter exists.

## 3. Total cost

| What gets labelled | Emails | Input tokens | Clef | Clef-omni | Clef-flash | Jev |
|---|---|---|---|---|---|---|
| Public, counted: Nigerian 3,332, Enron 29,767, CEAS-08 39,154, LLM-generated test set 6,776 | 79,029 | 122.5M | $29.40 | $18.37 | $4.65 | $5.14 |
| Raw corpora at their published sizes (SpamAssassin 6,047, TREC 2007 75,419). Not counted by us yet. Nazario raw not included. | 81,466 | 126.3M | $30.31 | $18.94 | $4.80 | $5.30 |
| Both Gmail accounts (102,385 + 22,566) | 124,951 | 237.4M | $56.98 | $35.61 | $9.02 | $9.97 |
| **Everything** | **285,446** | **486.2M** | **$116.68** | **$72.93** | **$18.47** | **$20.42** |

Public data only (the first two rows) comes to about $60 with Clef, or $9.45 with Clef-flash.

The test run in section 4 cost about 160k tokens, under 4 cents.

### How fast

Measured on 1,200 public emails sent to Clef from the laptop, raising how many run at once:

| Calls at once | Calls a second | Median time | 95th percentile | Errors |
|---|---|---|---|---|
| 8 | 9.7 | 0.77 s | 1.30 s | 0 |
| 16 | 15.5 | 0.81 s | 1.85 s | 0 |
| 32 | 15.6 | 1.36 s | 5.03 s | 0 |
| 64 | 2.5 | 2.54 s | 5.90 s | 5 TLS timeouts on the laptop's connection |

Cloudflare never returned a rate-limit error. Throughput tops out around 15.5 calls a second at 16 at once. At that rate, everything (285k emails) takes about 5 hours, and the public data alone under 3. The run cost about $0.44 (1.82M tokens).

## 4. What the test run showed

These are the same 50 emails, compared with the label each source gave them. It's a check that the questions work, not an accuracy result.

| Source (its label) | Clef-flash's top intents | Clef's top intents | Mean confidence, flash / Clef |
|---|---|---|---|
| Nigerian Fraud (fraud) | advance-fee 10/10 | advance-fee 10/10 | 0.39 / 0.82 |
| Nazario (phishing) | phishing 9, malware 1 | phishing 8, malware 2 | 0.29 / 0.55 |
| SpamAssassin (ham) | personal or work 9, marketing 1 | personal or work 9, marketing 1 | 0.58 / 0.79 |
| CEAS-08 (8 spam, 2 ham) | bulk 7, personal 2, marketing 1 | bulk 5, marketing 3, transactional 1, personal 1 | 0.36 / 0.50 |
| TREC 2007 (5 spam, 5 ham) | bulk 5, personal 4, marketing 1 | bulk 5, personal 4, marketing 1 | 0.43 / 0.61 |

Both models agree with the source labels on the clear cases. Clef is much more confident than Clef-flash. That matters, because the plan sends every answer under 0.6 confidence to the author. Clef-flash would send most rows.

CEAS-08 "spam" splits between bulk unsolicited and marketing. That is the hard boundary in the codebook, and the reason the old spam label can't be used as a single intent.

## 5. Recommendation

- **Labeler: Clef (27B)** for every public email. About $60 for the public data. Its confidence is high enough that the review queue stays small.
- **No second labeler.** Clef labels everything alone. Jev is not on Workers AI and the TypeSafe account has no funds, and a general model such as gpt-oss-120b (tested: about $2.79 for 5,000 emails) is left out to keep the cost to Clef. The write-up lists this as a limitation: label quality is measured only against the author's hand-checked gold set, not against a second model.
- **The author's mail** stays the author's decision (`training-plan.md` 4.3). Sending it to Clef costs about $57 and sends the mail text to Cloudflare, the same trade as sending it to Jev.

## 6. What this changes in the training plan

The plan fine-tunes Qwen3.5-0.8B and then Qwen3.5-2B. Clef-flash is open, Apache 2.0, and already trained to return calibrated decisions in this format. It could be the base model instead: fine-tune Clef-flash on our labels and compare it with the Qwen models trained from scratch. A 9B model needs LoRA on a 16 GB Kaggle GPU, and whether its vision encoder fits alongside has not been checked. This is an option, not yet in the plan.

## 7. Not checked

- The cfmove account is on Workers Paid with startup credits (the author, 24 Nov 2026). The login can't read billing, so the credit balance is unchecked.
- Section 3 used published sizes for the raw corpora. The measured counts are in `dataset-breakdown.md` and differ.
- Tokens per Gmail email (estimated at 1,900).

## 8. The labelling run: code and pilot (25 Nov 2026)

`mailrow/label.py` runs Clef over the kept rows on the VM. Each email is one call: Clef sees that email and the two questions, nothing else, so the order rows go out in never changes a label. Rows are sent in an order shuffled by a hash of `row_id`, so a run that stops early has labelled a fair mix of every source. Every answer is appended to `raw/<session>.jsonl` as it arrives, and a rerun skips rows already answered. Gmail rows are left out unless `--include-gmail` is passed. `finish` writes `labels.parquet` (every option's probability per row), `review.parquet` and `report.md`.

What Clef sees per email: the pseudonymised sender, subject, body cut at 8,000 characters, and a `facts` object holding only the parsed signals that are present (sender domain, display name claiming a brand, lookalike domain, reply-to mismatch, attachment types and risks, link domains and mismatches, forms, unsubscribe header, bulk service, language). Held-back authentication results and the recipient's own actions are never sent.

The token is the cfmove OAuth login, which lasts about an hour. `scripts/labeler/push_token.sh` refreshes it on the laptop and writes it to `~/.cf/clef_token` on the VM every few minutes, and the labeler re-reads that file on a 401. A scoped Workers AI API token would remove the laptop from the loop.

Pilot, 300 public rows from the VM: 0 failures, 25 calls a second at 16 at once (the laptop managed 15.5), 1,455 input tokens per email, $0.10.

| | |
|---|---|
| Public rows to label | 240,926 |
| Expected tokens | about 350M |
| Expected cost with Clef | about $84 |
| Expected time at 25 a second | about 2.7 hours |

The review rule in the plan (every answer under 0.6 confidence) would send half the rows to the author: 49.7% of the pilot. Clef's `confidence` field measures how concentrated the whole distribution is, and runs well below the top option's probability (median 0.60 against 0.80). The share under each cut:

| Cut | `confidence` below | top probability below |
|---|---|---|
| 0.4 | 35% | 11% |
| 0.5 | 42% | 23% |
| 0.6 | 50% | 31% |

Every probability is stored, so the cut can be chosen after the run without relabelling anything.

Chosen 25 Nov 2026: the cut is the top probability under 0.6, about 31% of the pilot.

## 9. The full run (25 Nov 2026)

All 358,968 rows sent to Clef were labelled, none failed: 240,926 public and 118,042 Gmail (company mail and one-off senders). The 4,996 Gmail conversations got personal or work by rule and the 1,928 sent emails are left for the author. Numbers are in `labels-report.md`.

| | |
|---|---|
| Billed tokens | 589.3M, about $141.43 |
| Of which duplicates | about 21.6M (about $5): two copies of the job ran for six minutes on the first start |
| Tokens per email | public 1,465, Gmail 1,812 |
| Speed | 41 calls a second at 48 at once (16: 35 a second, 96: 40 a second, no errors at any) |
| Stops | one: the laptop slept, the OAuth token ran out, and the job stopped itself after 10 minutes of 401s. Resumed with nothing redone. |

The review queue (top option under 0.6, or unclear) holds 101,928 Clef answers, 28.4% of all rows, too many to hand-check one by one. Split by what matters:

| Group | Rows |
|---|---|
| Gold rows under the cut | 110 |
| Clef and the source label disagree on harm | 3,695 |
| Harmful intents and cold outreach under the cut | 20,099 |
| Common intents (marketing, bulk, transactional, personal or work, unclear) under the cut | 82,029 |

One thing to know: Clef calls 3,529 of the author's Gmail company emails credential phishing, mostly with low confidence. 2,056 of them come from two senders, and others from google.com, gtbank.com, facebookmail.com and appleid.com. These look like real account and security notices. Clef doesn't see the held-back SPF, DKIM and DMARC results, and the trained model does, which is one place it can do better than the teacher.

## 10. Unsure answers dropped (25 Nov 2026)

The author has no time to review, so every unclear answer and every answer whose top option is under 0.6 is dropped from training and testing. `labels.parquet` keeps them, marked `use = false` with `drop_reason = clef_unsure`, so the choice can be undone. 262,036 rows are used, 101,928 dropped, and 1,928 sent emails have no intent.

What it costs:

| Intent | Used | Labelled | Kept |
|---|---|---|---|
| Malware delivery | 1,735 | 6,113 | 28% |
| Cold outreach | 299 | 2,014 | 15% |
| Extortion | 18 | 158 | 11% |
| Impersonation | 178 | 282 | 63% |
| Credential phishing | 11,060 | 23,263 | 48% |

- The rare intents lose the most. Extortion is left with 18 rows, too few to learn from, and cold outreach with 299, the class the project is about.
- What is left is the cases Clef found easy. A model trained and tested on it looks better than it would on real mail, where the hard cases still arrive. The write-up reports that test results cover only rows Clef was sure of.
- Clef's mistakes made with confidence stay in. Only the gold set can measure them.
