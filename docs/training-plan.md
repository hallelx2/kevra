# Training plan

How the decision model is built, labelled, trained, checked and compared. Written 24 Nov 2026. The data it uses is in `dataset-breakdown.md`, the labels in `intent-codebook.md`.

## 1. What gets built

A small language model trained to make decisions instead of writing text. For each email it gets one shared context and a batch of questions, and returns a probability for every allowed answer:

| Question | Answers |
|---|---|
| What does the sender intend? | the ten intents |
| Is it bulk? | yes, no |
| Would this person want it? | wanted, neutral, unwanted |
| What should happen to it? | inbox, promotions or digest, warn, quarantine, block |

The probabilities have to be calibrated. Across many emails, answers given 0.8 should be right about 80% of the time.

**On the name.** RLCD (reinforcement learning for calibrated decisions) is TypeSafe's name for how Jev is trained. TypeSafe publishes what the model returns, not the recipe. This plan is our own build of the same idea: decisions plus calibrated probabilities, trained with a decision reward and a proper scoring rule. It is not Jev's method, and the write-up says so.

## 2. Models

| Role | Model | Notes |
|---|---|---|
| Decision model, first | [Qwen/Qwen3.5-0.8B](https://hf.co/Qwen/Qwen3.5-0.8B) | full fine-tune fits a 16 GB GPU, quick to iterate |
| Decision model, scale-up | [Qwen/Qwen3.5-2B](https://hf.co/Qwen/Qwen3.5-2B) | LoRA on a 16 GB GPU. Qwen published sparse autoencoders for the 2B base, so the trained model can be inspected. |
| Labeler | Clef 27B (Cloudflare Workers AI) | 11-way intent Choice and a bulk Noul per email. Same format as Jev. See `labeler-cost.md`. |
| Baseline 1 | XGBoost | structured features only |
| Baseline 2 | a small fine-tuned encoder classifier | text only |
| Baseline 3 | a general LLM, prompted | everything, zero-shot |

Both Qwen sizes are Apache 2.0, so trained weights can be published. Checked on Hugging Face 24 Nov 2026.

## 3. Input format

Every email becomes one prompt:

```
STATE
  features:   { who: {...}, path: {...}, links: {...}, attachments: {...},
                form: {...}, bulk: {...}, present: [who, links, form, ...] }
  message:    { subject: "...", body: "..." }      # body cut to a token budget
  recipient:  { history with this sender, or "none" }
QUESTIONS
  Q1 intent        A..J
  Q2 bulk          yes / no
  Q3 interest      wanted / neutral / unwanted
  Q4 action        inbox / promotions / warn / quarantine / block
```

The model never generates free text. After the prompt, each question's answer is read as the softmax over that question's option tokens only. One forward pass per question (or one pass with all four answer slots) gives all the probabilities.

Missing groups are written as absent, not left out silently, and the `present` list says which groups the row has. During training, groups are randomly dropped from rows that have them (feature dropout), so the model learns to decide on a body-only email as well as a full one, and doesn't learn "no headers means spam".

Addresses, domains and IPs are hashed before they enter a prompt, in every source alike, so the text style never shows which source a row came from. Public domains (brands, free mail, bulk services, Tranco's top 100,000) are kept in the clear, because lookalikes only show up against the real name. The rules are in `parser.md`.

## 4. Labels

### 4.1 Pipeline

1. **Codebook.** `intent-codebook.md` is the single definition.
2. **Clef labels every public email.** Intent as an 11-way Choice (ten intents plus unclear) with the codebook as criteria, bulk as a Noul. Its probabilities are kept, not just the top answer.
3. **No second labeler.** Clef labels alone, to keep the cost to Clef. This is a stated limitation: label quality is measured only against the gold set (step 5), and the gold set's agreement with Clef is reported as Cohen's kappa, per intent.
4. **Unclear and low confidence are dropped.** Every "unclear", and every Clef answer whose top option has under 0.6 probability, is left out of training and testing alike. The author chose on 25 Nov 2026 not to review them (101,928 rows, 28%). Sent mail has no intent and is left out too. See `labeler-cost.md` section 10.
5. **Hand-checked gold set.** The author labels about 50 emails per intent (around 500) plus 500 random ones. This is the ground truth for testing. Nothing in it is used for training.
6. **Source labels as a sanity check.** Rows Clef calls harmless that the source called phishing (and the reverse) are counted and sampled for review. Neither side is assumed right.
7. **Source labels as a second training signal.** A dataset's own label (Nazario phishing, Nigerian Fraud, SpamAssassin ham) doesn't come from Clef. Where it and Clef agree, the row trains at full weight. Where they disagree on harm and the author hasn't reviewed the row, it trains at a lower weight, so neither side is trusted outright.
8. **Rule signals from the parser.** A few high-precision rules over parsed features give a signal that doesn't come from Clef, for the intents where Clef was least sure in the pilot: an executable or macro attachment or an archive hiding one points to malware delivery, and a lookalike sender or link domain together with a password form points to credential phishing. Rules are not a second labeler. They lower a row's weight when they contradict Clef, and send it to the author when the row is in a rare harmful intent.

### 4.5 What learning from Clef means

For intent, the student learns Clef's judgement: a 0.8B or 2B model trained on a 27B model's probabilities is distillation, and the plan says so. Its intent accuracy is capped near Clef's, and a mistake Clef makes consistently is a mistake the student learns. The parsed features help it predict Clef's answer, not correct it.

Three things don't come from Clef and are this project's own:

- **Interest**, from the author's own actions (read, replied, starred, marked spam).
- **The action**, from the author's cost table and stage 2. Clef says what an email is, not what to do with it. Stage 2's reward still takes the intent from Clef on rows the author hasn't labelled, so its intent half inherits Clef's errors too.
- **The measuring stick.** Every result is scored against the author's gold set and the source labels, never against Clef.

The write-up lists this as a limitation: intent is distilled from one teacher, and each correction the author makes in review is the only way past it. A student that matches Clef on the gold set is a distillation result, still worth having (13 to 30 times smaller, free to run, the mail never leaves the machine), and it is reported as that, not as better understanding of intent.

### 4.2 Rare intents

Extortion, impersonation and malware will be thin even after relabelling. Extra examples can be generated with an LLM, following the codebook. Generated emails are:

- used for training only, never for testing
- marked `synthetic` in provenance
- capped at a share of each intent's training rows (start at 30%), and the model is tested with and without them

### 4.3 The author's mail

Two options, decided by the author:

- **A. Label locally.** The public-data model labels the author's Gmail on the laptop, and the author corrects a sample by hand. No mail leaves the machine. Slower, and more honest, since it's the author's own judgement.
- **B. Label with Clef.** Faster, about $57 for both accounts. The mail text goes to Cloudflare's API.

As of 24 Nov 2026 the author chose to export both mailboxes on the project's own Google Cloud VM (section 9), not only on the laptop.

Interest labels never need a labeler. They come from the author's own actions (codebook section 3).

### 4.4 Cost

Measured 24 Nov 2026, in full in `labeler-cost.md`. Each email costs about 1,550 input tokens, two-thirds of it the codebook questions. Output is free. Labelling the public data with Clef (27B, $0.24 per million input tokens) costs about $60. Adding both Gmail accounts brings it to about $117. The cfmove account is on Workers Paid with startup credits. At 15.5 calls a second, labelling everything takes about 5 hours.

## 5. Splits

- **Near-duplicate clusters stay together.** MinHash clusters over normalised text. A cluster is all in training or all in testing.
- **Held-out by time.** Everything labelled 2015 or later from Nazario, plus the LLM-generated set, plus the newest 10% of the author's mail, is test only. It measures what the model does on mail newer than most of its training.
- **Held-out by source.** One full source (for example CEAS-08) is left out of one training run and used to test, to measure how much the model has learned the sources rather than intent.
- **Gold set.** The ~1,000 hand-labelled emails, test only. The 500 random ones are drawn (250 Gmail, 250 public, split `gold`). The ~500 picked per intent come after the Clef run.
- **Training / validation.** What remains, split 90 / 10 by cluster.

## 6. Training

### Stage 1: supervised warm start

Train on all four questions with log loss on the labelled answers. Log loss is a proper scoring rule, so it already pushes toward honest probabilities.

- Intent uses Clef's probabilities as soft targets where there is no human label, and the human label where there is one.
- Interest and action only on the author's mail, where they exist. Other rows skip those questions in the loss.
- Classes are reweighted so the rare harmful intents count.

### Stage 2: reinforcement learning on the decision

The model picks an action. The reward is minus the cost of that action from the table below, plus a calibration term:

```
reward = − cost(true intent, true interest, chosen action)
         − λ · Brier(predicted probabilities, true answers)
```

The Brier term means the model can't gain by being confident and wrong. Trained with GRPO: several sampled actions per email, each scored against the group's average.

### Cost table (draft, author to set)

Rows are the truth, columns the action. Higher is worse.

| Truth → action | inbox | promotions | warn | quarantine | block |
|---|---|---|---|---|---|
| Harmless, wanted (personal, cold outreach, transactional, marketing) | 0 | 2 | 3 | 8 | **20** |
| Harmless, neutral | 0 | 0 | 2 | 6 | 15 |
| Harmless, unwanted (incl. bulk unsolicited) | 2 | 0 | 1 | 2 | 4 |
| Harmful (phishing, fraud, malware, impersonation, extortion) | **15** | 10 | 3 | 0 | 0 |

The biggest numbers say what the project is about: blocking mail someone wants is the worst mistake, and letting harmful mail into the inbox is the second worst.

### Two ways to choose the action

| | Policy in the model | Policy in code |
|---|---|---|
| How | the model's action answer, trained by stage 2 | the model gives intent and interest, code picks the action with the lowest expected cost from the table |
| Change the costs | retrain | edit the table |
| Role | the RL experiment | the main path |

Both are built and compared on the same test sets. Code-side policy is TypeSafe's own advice for System One models: keep policy explicit, keep judgements reusable.

## 7. Calibration

- Reliability diagrams and expected calibration error (ECE) per question, on the gold set and each held-out set.
- If the model is consistently over- or under-confident, fit temperature scaling on validation and report before and after.
- Calibration is checked per source and per year too, since a model can be calibrated overall and badly off on modern mail.

## 8. Evaluation

Every model, including the baselines, on the same test sets:

| Metric | Why |
|---|---|
| Harmful mail caught (recall per harmful intent) | the safety number |
| Wanted mail blocked or quarantined | the cold-outreach number |
| Cold outreach reaching the inbox | the project's own question |
| Intent macro-F1, against the gold set | how well intent is understood |
| Intent agreement with Clef, on the same rows | how much of the student is Clef. Read next to the gold-set score: high agreement with a lower gold score than Clef's means Clef's errors were learned |
| Clef itself, against the gold set | the teacher's ceiling, per intent (Cohen's kappa) |
| Mean cost per email, from the table | the decision quality in one number |
| ECE and Brier per question | calibration |
| Latency per email, cost per 1,000 emails | whether it's usable |

Plus three shortcut tests, each reported:

- **Presence flags alone.** A model given only which groups are present, no content. If it scores well, the data has a shortcut.
- **Source alone.** Can the source be predicted from the features? If yes, check the model isn't using that.
- **Preprocessed style.** Not needed while the Biggest set is dropped. Kept in case it comes back.

## 9. Compute

The laptop has no GPU (Intel UHD 620, 31 GB RAM), so training runs elsewhere. Kaggle notebooks with a 16 GB GPU fit both Qwen sizes. Kaggle's current weekly GPU quota is not checked yet.

Data work runs on a Google Cloud VM, `spam-data` (e2-standard-8, 200 GB, europe-west4-a, project `mbprep-selfhosted`), because the laptop downloads at about 25 KB/s and the VM at about 85 MB/s. It holds the raw public corpora and both Gmail exports in `~/data`. The Gmail logins are in `~/.gmailcreds`, readable only by the user. The VM, its disk and the logins on it are deleted when the data work is done, and the write-up says the mail was processed there.

Laptop jobs: XGBoost, evaluation, the write-up.
VM jobs: downloads, the Gmail export, parsing, feature extraction, hashing, dedup and splits, labelling calls. The hashing key is `~/.gmailcreds/hash_key` on the VM and goes when the VM goes, so hashes made later can't be matched to these. Anything that needs the same hashes again (new Gmail mail, a rerun) has to happen before the VM is deleted, or the key is moved somewhere private first. That's the author's decision.
Kaggle jobs: stage 1 and stage 2 training, the encoder baseline.

If the author's mail goes to Kaggle:

- hashed addresses and IPs only, uploaded as a private dataset
- after training, the dataset, every notebook version that read it, and their outputs are deleted
- the write-up records that it was uploaded and deleted

Disk: about 8 GB free on the laptop on 24 Nov 2026. Raw corpora and parquet files go in `data/` (git-ignored), and the space is checked before each download.

## 10. Order of work

1. Count the raw corpora. Done 24 Nov 2026, see `dataset-breakdown.md`.
2. Parser: raw message → one row with every feature group and presence flags. Same code for public raw mail, table datasets and Gmail. Built 24 Nov 2026 (`mailrow/`, described in `parser.md`), run on the VM.
3. Gmail exporter for both accounts (`scripts/export_gmail.py`, raw RFC 822 plus labels). Done 24 Nov 2026 on the VM: 102,514 and 22,583 messages. Hashing happens in the parser.
4. Near-duplicate clustering and splits. Done 24 Nov 2026 on the VM (`mailrow/dedup.py`, described in `splits.md`, numbers in `splits-report.md`): 365,892 rows kept from 561,442, leakage audit 0 of 4,982.
5. Labelling: Clef run, author review, gold set. Clef run done 25 Nov 2026: 358,968 rows, $141 (`mailrow/label.py`, `labeler-cost.md` sections 8 and 9, `labels-report.md`). No author review: unsure answers are dropped (`labeler-cost.md` section 10). Curated set written 25 Nov 2026: 262,036 rows in `~/data/curated` (`python -m mailrow.label curate`, counts in `curated-report.md`). Gold hand labels still open.
6. Baselines: XGBoost and the encoder classifier.
7. Stage 1 on Qwen3.5-0.8B, then calibration check.
8. Stage 2 (RL) on 0.8B, both action policies.
9. Repeat 7 and 8 on Qwen3.5-2B.
10. Evaluation across every model and test set, shortcut tests, write-up.

## 11. Decisions that are the author's

- The cost table values.
- Whether the author's mail is labelled locally or with Clef (4.3).
- Whether Clef-flash replaces the Qwen models as the base for fine-tuning (`labeler-cost.md` section 6).
- Whether the author's mail is uploaded to Kaggle and deleted after (9).
- How many hours to spend hand-labelling the gold set.

## 12. Limitations to report

Decided 25 Nov 2026: train on the curated set as it stands and report these, rather than fix them now. Each can be worked on later.

1. **Intent is distilled from Clef.** The model learns Clef's intent labels, so on intent it can only approach Clef, not pass it. Interest, the action and the evaluation are not distilled (4.5).
2. **Only the confident answers are used.** 101,928 rows where Clef was unclear or its top option was under 0.6 are left out of training and testing. What remains is the easier mail, so test scores will be higher than on real mail, which still brings the hard cases. Scores are reported as covering confident rows only.
3. **Confident Clef mistakes stay in.** Nothing measures them until the gold set is hand-labelled. Until then every score is agreement with Clef or with the datasets' own labels, not with a person.
4. **Rare intents are thin.** Used train rows: extortion 14, impersonation 4, cold outreach 265, malware 873. Extortion and impersonation are too few to learn from, and their per-intent scores are reported as not measured.
5. **Impersonation sits almost entirely in the time test.** 174 of its 178 used rows are in `test_time`, because the mail that carries it is the newest. The model is tested on an intent it barely saw in training. The same shift, weaker, affects credential phishing (5,161 test_time, 5,166 train) and bulk unsolicited (5 in test_time).
6. **No cold outreach from the author's sent mail.** A rule for it was tried on 25 Nov 2026: first email to every recipient, not a reply, no wording about earlier contact, no application, order or support subject. 285 sent emails passed, and about 6 to 8 were real cold pitches. 237 were event mail to people who had registered. The rule was not used, and sent mail stays out of training.
7. **Not done, left for later.** Generated cold outreach, extortion and impersonation examples for training (4.2), and adding back the unsure cold-outreach rows as a weak label (1,715 rows). Both would raise the rare-intent counts, and neither touches the test set.
8. **Gmail phishing that may be security notices.** Clef called 3,529 of the author's company emails credential phishing, many from google.com, gtbank.com, facebookmail.com and appleid.com. Clef did not see the authentication results, so some of these are likely real security notices labelled as phishing. They are in the curated set as Clef labelled them.
