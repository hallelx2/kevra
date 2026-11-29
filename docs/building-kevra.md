
# Kevra — Teaching a Small Model to Let My Cold Emails Through

## I spent a week building a 0.8B model that decides what to do with an email by asking two questions a spam filter never separates, what the sender wants and whether I want it, and here is the whole thing in order, the data, the labels, every model, the numbers, how I ran it all from my laptop without opening a browser, and what is still broken.


Every email you have ever sent to a stranger went through a filter that was trying to answer one question, which is whether this message looks like spam, and for most of the history of email that question was good enough, because the mail that arrived from people you didn't know was mostly people selling pills and replica watches. The thing is, that is not the world anymore, because a lot of the mail I care about most is a stranger writing to me with a real offer, a founder pitching me something, a researcher asking for data, someone who found my work and wants to collaborate, and on the other side of it I send a lot of cold email myself, and for a while I was convinced the spam filters at the big mail services were quietly stopping mine from reaching the people they were meant for. I can't see inside those filters, so I can't prove which of my emails they held back, but I could see the replies that never came, and when a cold email of mine does land in spam it doesn't bounce and nobody tells me, it just disappears, and the person on the other end never gets the chance to decide whether what I'm offering is useful to them.

What bothered me is that the filter is judging the wrong thing. A cold email and a spam blast look alike on the surface, a stranger, an offer, a link, but one of them is a person writing to another person and the other is a machine writing to a million, and those are not the same kind of mail even when the words overlap. So I split the decision into two questions that I think every filter is quietly mixing up. The first is what the sender wants, whether this is a colleague, a receipt, a newsletter, a cold pitch or somebody trying to steal a password, and that answer is the same whoever receives the email. The second is whether this particular person wants it, because the same newsletter is wanted by one reader and junk to the next, and the same cold pitch is a lucky break for one person and noise for another.

The action, which is inbox, promotions, warn, quarantine or block, should come from both of those together, and I set myself three rules from the start. Blocking is only for mail that means harm, harmless mail nobody wants gets moved down and never thrown away, and a cold email is never blocked, it reaches the inbox or not depending on whether this person is likely to want it. So instead of complaining about somebody else's filter I trained my own model, and I want to be clear that it is a step past a spam classifier rather than a better one. A classifier hands you a label, spam or not spam, and leaves somebody else to turn that label into what happens to the mail, while a decision model is trained on what each outcome costs, so blocking a wanted email is expensive, letting phishing into the inbox is expensive, and moving a harmless email to promotions is cheap, and what it gives you back is the action itself with a probability behind it. Kevra is the model I built to make that decision, and this article is everything that went into it, in the order it happened, between the 24th and the 29th of November.

## What Kevra actually is

Kevra is what TypeSafe calls a System One model, which is a language model trained to make decisions rather than write text. I first ran into the idea with Jev, TypeSafe's model, and Cloudflare has its own family of them called Clef, and the shape is always the same: you give the model one shared piece of context and a list of closed questions, and it gives you back a calibrated probability for every allowed answer, in one forward pass, with nothing generated at all.

Under the hood Kevra is Qwen3.5-0.8B, fully fine-tuned. Each email becomes one prompt that holds the facts my parser pulled out of the message, the subject and body, and my history with the sender, and the prompt ends in four questions. After each question the answer is read straight off the model as a softmax over that question's option tokens, and every option is chosen to be a single Qwen token, so I never sample a word and nothing can come back that isn't one of the allowed answers.

<!-- table: The four questions | What Kevra answers, **in one pass** -->
| Question | Answers |
|---|---|
| What does the sender intend? | ten intents, five of them harmful |
| Is it bulk? | yes, no |
| Does the recipient want mail like this from this sender? | wanted, neutral, unwanted |
| What should happen to it? | inbox, promotions, warn, quarantine, block |

I should say clearly that TypeSafe and Cloudflare publish what their models return and not how they train them, so Kevra is my own build of the same idea, trained with a decision cost and a proper scoring rule, and it is not their recipe.

## Ten things an email can want from you

Before anything could be trained I needed a definition of intent that two people could read and agree on, so I wrote a codebook with ten intents, and the important design choice in it is that intent never depends on whether you wanted the mail. A newsletter you hate is still marketing and a cold pitch you loved is still cold outreach. The labeller works down the list and stops at the first yes, and the harmful ones come first on purpose, because a "receipt" that links to a fake login page is phishing however much it looks like a receipt.

<!-- table: The codebook | Ten intents, **harm first** -->
| Intent | Harmful | What it looks like |
|---|---|---|
| Malware delivery | **yes** | "open the attached invoice", a macro document |
| Credential phishing | **yes** | "verify your account" on a fake bank page |
| Impersonation | **yes** | a fake CEO asking for gift cards |
| Extortion | **yes** | "pay or we publish" |
| Advance-fee fraud | **yes** | 419 letters, lottery wins |
| Transactional | no | receipts, one-time codes, sign-in alerts |
| Marketing | no | a newsletter from a company you deal with |
| Bulk unsolicited | no | classic spam, unwanted but not dangerous |
| Cold outreach | no | a stranger writing to you with a real offer |
| Personal or work | no | colleagues, friends, clients |

Bulk sits alongside it as its own question, because it is a fact about how the mail was sent rather than a verdict, and marketing is bulk and perfectly fine, while a cold email sent one at a time from a sales tool is not bulk at all.

## The data, starting with my own mailboxes

The model had to be built on real mailboxes, because they are the only data with a real person on the receiving end, so I exported both of my Gmail accounts, 102,514 messages from the main one and 22,583 from the second, and those carry the one thing no public dataset has, which is a record of what I read, replied to, starred and ignored.

The export itself is a small story. I use the Google Workspace CLI, `gws`, for almost everything I do with Google, and I run my own fork of it, because upstream only holds one login per config directory, and my fork carries named profiles, so one binary holds all my accounts and I can say `gws --profile <name>` and act as any of them. That made the export straightforward: each profile hands its OAuth client and refresh token to `gws auth export --unmasked`, which drops it into a credentials file on my data VM, and a small exporter of mine walks the whole mailbox through the Gmail API, sixteen fetches at a time, writing the raw RFC 822 messages with Gmail's labels into compressed shards, Spam and Trash included, and it resumes wherever it stopped. The fork also fixed a bug that would have bitten me here, which is that upstream kept serving a cached access token after you signed in again with new scopes, so you got `403 insufficient authentication scopes` straight after a login that had just granted them, and in my fork each cached token remembers which credential minted it and a new login clears the cache. I'll come back to the other things the fork does differently further down, because they turned out to matter for how I work in general.

A personal mailbox is short on the bad stuff though, and trust me when I say I was surprised by how short. Gmail deletes spam after 30 days, so out of more than a hundred thousand messages my main account held 70 spam emails, and I almost never receive phishing or fraud. So I added public corpora to cover what my inbox can't: the raw TREC 2005 collection from NIST, the SpamAssassin corpus, Jose Nazario's phishing mailboxes going up to 2025, Enron, CEAS-08 and the later TREC sets from a unified Hugging Face collection, the Nigerian Fraud set, which is the only clean advance-fee label anywhere, and a set of LLM-generated phishing that I kept for testing only. I also dropped some popular sets on purpose. The "biggest spam ham phish" set on Hugging Face has been lowercased with its punctuation stripped, a quarter of it is duplicated and none of it has headers, so a model trained on it learns that set's style rather than intent, and the v2.0 phishing set has exactly equal classes, which means it was resampled, and is mostly URLs rather than emails.

The uncomfortable fact underneath all this is that only two of my ten intents came labelled anywhere, phishing and advance-fee fraud. Cold outreach, the class the whole project is about, had zero labels in every public set, and so did malware, impersonation and extortion, so relabelling everything was going to be its own job.

## One parser for every source, and the privacy rules

Everything goes through one parser that I wrote for this, called `mailrow`, which turns any email from any source into a single row, and the trick that makes it work across sources is that table datasets, which only kept a sender, a date and a body, are first rebuilt as a minimal message so they go through exactly the same functions as a raw email from Gmail. A row carries groups of features: whether the sender is who they claim to be, with lookalike domains and display names that name a brand the address doesn't own, the path the mail took, where the links really go, what the attachments really are from their bytes rather than their extensions, how the message is built, whether it was sent at scale, my history with the sender, and a set of presence flags that say which groups the row has, so that a missing header is never read as a signal.

There were three traps I had to handle before computing anything. Some of the corpora still carry the verdicts of the filter that received them, headers like `X-Spam-Status`, and those are another system's answer, so they are stripped. SPF, DKIM and DMARC results are stored but held back, because most of the public data predates them, and a model trained on it would happily learn that no authentication means spam, which fails completely on modern mail. And what I did with each email, read, starred, replied, is a label, never an input.

My mail holds other people's addresses and private conversations, so privacy rules apply to every source alike, which also stops the text style from giving the source away. Addresses become a keyed hash, domains stay readable only when they are public, which means brands, free mail, bulk-sending services and Tranco's top hundred thousand, and every other domain and every IP becomes a hash too, with the key living only on my data VM. A check scans every row and fails the run on any unhashed address in a Gmail row. When it all ran, 561,442 messages went in, 561,442 rows came out, with zero parse errors and zero leaks in my mail.

## Throwing away the copies

The public corpora copy each other more than I expected, and some of them row for row, so the next step merged exact duplicates, keeping the raw version with headers when a table copy of the same email existed, and then clustered near-duplicates with MinHash, because spam campaigns and newsletter templates send thousands of near-identical variants, and a cluster has to go to one split as a whole or the test set is quietly full of training mail.

<!-- table: Deduplication | 561,442 parsed, **365,892 kept** -->
| | Rows |
|---|---|
| Parsed | 561,442 |
| Exact duplicates dropped | 185,647 |
| Copies from another dataset's version | 8,640 |
| Empty, drafts, whole mailboxes in one cell | 1,263 |
| **Kept** | **365,892** |

The splits were built around one idea, which is that a model should be tested on mail newer than the mail it learned from. So everything from Nazario after 2015, the LLM-generated set and the newest 10 percent of each of my mailboxes went into a split I call `test_time`, 500 random emails were set aside as a gold set, the rest of the gold emails' clusters became `gold_cluster`, and what remained was split 90 to 10 into train and val by cluster. An independent audit recomputed MinHash for 4,982 test rows against all of train and val without using the clusters, and found zero near-duplicates.

## 360,000 labels for $141

Nobody hand-labels 360,000 emails, and I certainly wasn't going to, so I used Clef, Cloudflare's 27B decision model on Workers AI, which speaks exactly the same language Kevra does. Each email was one call holding the pseudonymised sender, the subject, the body cut at 8,000 characters and the parsed facts, and the questions were an 11-way intent choice, the ten intents plus "unclear", with the codebook as the criteria, and a bulk yes or no. Clef labelled all 358,968 rows I sent it with zero failures, running at 41 calls a second, and it billed 589 million input tokens, which came to about $141, because output tokens are free on a model that doesn't write anything.

I didn't have the time to review the uncertain answers, so I made a call that shaped everything after it: every "unclear" answer, and every answer whose top option was below 0.6, was dropped from training and testing alike. That was 101,928 rows, 28 percent, and the 262,036 rows left became the curated set every model in this article trains and tests on. Honestly, the rare classes paid for that decision, because cold outreach kept only 15 percent of its labels and ended with 299 rows, extortion kept 11 percent and ended with 14 training rows, and impersonation ended with 4 training rows, while 174 of its 178 usable rows landed in `test_time`, since the mail that carries it is the newest. Every model I trained was going to be tested on an intent it had barely seen.

There is one more thing I want to be upfront about, because it colours every number until the gold set. On intent, Kevra learns Clef's judgement, and a 0.8B model trained on a 27B model's probabilities is distillation, so its intent accuracy is capped near Clef's and any mistake Clef makes consistently is a mistake Kevra learns. Three things are not distilled at all, which are whether I want the mail, which comes from my own behaviour, the action, which comes from my own cost table, and the gold set, which was labelled separately.

## Two baselines, and where they broke

Before Kevra I trained the two models anybody would reach for first, on exactly the same rows and the same scoring code. The first was XGBoost over 58,509 features from the parser plus a bag of words, and the second was ModernBERT, a 149M parameter encoder, reading the subject, the extracted facts and the body. On mail that looked like their training mail, both were excellent, agreeing with Clef on 98.5 and 98.9 percent of val, with almost perfect calibration. On newer mail, both fell off a cliff.

<!-- table: Baselines on newer mail | Both drop **15 points** on test_time -->
| | XGBoost | ModernBERT |
|---|---|---|
| val accuracy | 98.5% | 98.9% |
| test_time accuracy | 83.0% | 82.6% |
| test_time harmful recall | 64.4% | 65.8% |
| test_time malware recall | 7.3% | 5.5% |
| test_time impersonation recall | 0% | 0% |
| test_time calibration error | 0.122 | 0.144 |

The fact that two models this different failed on the same rows told me the gap was in the data more than the features, and splitting the encoder's score by source made it obvious, because it scored 96.3 percent on my own newer mail and 57.5 percent on the newer public corpora. Then a second XGBoost model, given the same inputs, could name which corpus an email came from 98.6 percent of the time, which meant any of these models could be leaning on recognising the dataset rather than reading the email, and I'll come back to how I tested that.

Getting the encoder right also turned up seven bugs, and two of them are worth knowing if you train on Kaggle's T4s. A T4 tells PyTorch it supports bf16, which it only emulates, so training ran three times slower than it should until I switched it to fp16 with loss scaling. And weighted cross-entropy with a mean reduction divides by the weights inside each micro-batch, so a rare row's pull on the model changed every time an out-of-memory error halved the batch, which I fixed by summing the loss and dividing by the whole step's weight.

## Kevra stage 1: what is this email?

Stage 1 trains the intent and bulk answers, and it learns from Clef's full probability distribution rather than just its top answer, so a row Clef was torn about teaches the model that it is torn. During training I randomly drop feature groups from rows that have them, so Kevra learns to decide on a body-only email as well as a fully headered one. The probes said one pass over all 216,049 training rows would take about 24 hours at 2.5 rows a second, which is three Kaggle sessions and most of a week's GPU quota, so I capped each intent at 12,000 rows and weighted every kept row back up by how many it stood in for, which left 59,723 rows and a run that fit in one session. It ran on two T4s, trained for 316 minutes, and never once produced a non-finite answer.

<!-- table: Kevra stage 1 | Holds **95.5%** where the baselines fell to 83% -->
| | Kevra | ModernBERT | XGBoost |
|---|---|---|---|
| val accuracy | 98.4% | 98.9% | 98.5% |
| **test_time accuracy** | **95.5%** | 82.6% | 83.0% |
| test_time, public mail | **89.2%** | 57.5% | – |
| test_time harmful recall | **95.5%** | 65.8% | 64.4% |
| test_time malware recall | **65.0%** | 5.5% | 7.3% |
| test_time phishing recall | **95.6%** | 69.3% | 68.3% |
| test_time calibration error | **0.005** | 0.144 | 0.122 |
| cold emails found, test_time and val | **32 of 33** | 17 of 33 | 6 of 33 |

This is the result that made the project feel real to me. On mail like its training mail, Kevra ties the other two, but on newer mail it holds 95.5 percent where both baselines drop to about 83, and almost all of that gain is in the newer public corpora where the encoder had collapsed. Harmful recall goes from about 65 percent to 95.5, and the probabilities stay calibrated while doing it, with a calibration error of 0.005 against 0.14.

It found cold outreach too, 32 of the 33 cold emails across val and the time test where XGBoost found 6, though it over-calls it, with a precision between 33 and 47 percent, mostly by reading personal mail between strangers in the old public corpora as cold pitches. Impersonation stayed at zero, because with four training rows every one of the 174 test emails went to advance-fee fraud, a neighbouring scam, and the malware it missed mostly went to phishing, which is at least still harmful. One email at a time on a T4, Kevra decides in about 100 to 160 milliseconds, while on a four-thread CPU it takes two to four seconds, because the linear-attention layers fall back to plain PyTorch there, so CPU deployment of this size isn't usable per email yet.

## Is it just recognising the dataset?

The source model had shown that the inputs give the corpus away, so I needed to know how much of Kevra's lead was memory of which dataset an email came from. The cleanest test is to leave a whole corpus out of training, along with every near-duplicate cluster that touches it, and score its rows afterwards, so I ran Kevra again with CEAS-08 held out and compared it row for row against the full run.

<!-- table: Held out by source | Kevra loses **1.5 points**, XGBoost twice that -->
| CEAS-08 val rows (2,462) | in training | held out | lost, 95% interval |
|---|---|---|---|
| Kevra | 99.6% | 98.1% | **1.5** [0.9, 2.0] |
| XGBoost | 99.2% | 96.1% | 3.1 [2.4, 3.8] |

On a corpus it had never seen, Kevra agreed with Clef on 98.1 percent, against 98.5 on the sources it did train on, so training on a source buys it about a point and a half of familiarity and no more. XGBoost lost 3.1 points on CEAS-08, 3.6 on Enron and 4.6 on TREC-07, and the most interesting part was a source-blind XGBoost, where I removed 11,547 obvious tells like header artefacts, history and list footers, and it lost exactly the same amount, because it could still name the corpus 95.8 percent of the time from the shape of the mail, HTML or plain text, images and link counts. That settled the question for me, because holding a corpus out cost the baselines 3 to 5 points while newer mail cost them 15, so the time-test failure is mail that has changed, and Kevra's 95.5 percent there is the gap that actually matters.

## The gold set, and Clef's own mistakes

Every number up to here is agreement with Clef, so I needed a label that wasn't Clef's. I don't hand-label, so Claude labelled the 390 usable gold emails against my codebook without seeing Clef's answer or any model's answer, and I read through all 390 afterwards and changed none of them. Claude agreed with Clef on 373, which is 95.6 percent, and the interesting part was the disagreements, because 15 of the 17 were my own mail and 11 of those were Clef calling automated mail, notifications and receipts, personal or work. Every model learned from Clef, so that mistake is sitting in the training labels too.

<!-- table: The gold set | On 390 emails, **the models tie** -->
| model | vs gold | harmful caught | vs Clef |
|---|---|---|---|
| Kevra | 96.7% | 13 of 13 | 97.4% |
| Kevra, CEAS-08 held out | 96.9% | 13 of 13 | 97.7% |
| ModernBERT | 96.9% | 13 of 13 | 97.2% |
| XGBoost | 96.2% | 13 of 13 | 98.2% |

On 390 emails one email is a quarter of a point, so these tie, and the gold set is mostly familiar mail with 13 harmful emails in it, which means it can't separate the models the way the time test does. The detail I like is that XGBoost was the closest to Clef and the furthest from the gold labels, which is exactly what you would expect from the model that copied Clef's quirks most faithfully.

## Kevra stage 2: what should happen to it?

Stage 2 is where the project stops being a classifier. It starts from the stage 1 weights and adds the other two answers, whether I want the mail and what to do with it, and the first problem was that "do I want this" had no labels anywhere, so I built them from what I actually did. Mail is wanted if I replied to it, starred it or filed it under a label of my own, or if I've written to the sender, replied to their earlier mail or read at least half of at least five earlier emails from them. It is unwanted if none of that holds and I left at least twenty earlier emails from the sender almost all unread, and neutral if there are at least five earlier emails and none of the rest. Everything else is unknown, which includes every first contact, so almost every cold email is unknown by definition, and Kevra has to guess.

Then the action is trained against a cost table, where the rows are the truth and the columns are what Kevra did, and higher is worse.

<!-- table: The cost table | Blocking wanted mail costs **20** -->
| truth → action | inbox | promotions | warn | quarantine | block |
|---|---|---|---|---|---|
| harmless, wanted | 0 | 2 | 3 | 8 | **20** |
| harmless, neutral | 0 | 0 | 2 | 6 | 15 |
| harmless, unwanted | 2 | 0 | 1 | 2 | 4 |
| harmful | **15** | 10 | 3 | 0 | 0 |

The two biggest numbers say what the project is about, because blocking mail somebody wants is the worst mistake there is and letting harmful mail into the inbox is the second worst. Harmful intents take the harmful row whatever my interest, bulk spam takes the unwanted row, and everything else takes the row of my interest, and since Clef's intent comes as probabilities, the cost of an action is its expectation over the rows.

I trained the action two ways. The first is GRPO, the reinforcement learning method behind a lot of recent reasoning models, where for each email I sample eight actions from Kevra's own answer, score each one's reward, which is minus its cost, against the group's average and spread, and push the model towards the better ones. The second is what I call exact, which minimises the expected cost under Kevra's answer directly, and the honest observation is that GRPO is estimating exactly that same quantity by sampling, and with only five possible actions I can just compute it. Around both, stage 1's intent and bulk losses stay switched on as an anchor, interest gets its own loss on rows where it's known, and both intent and interest get a Brier term, because under GRPO a per-email constant in the reward cancels against the group average, so calibration has to be paid for separately.

Before stage 2, any intent model can already pick an action by taking the cheapest one given its intent answer and an average interest for that intent, so that is the bar.

<!-- table: Routing cost per email | Stage 2 closes **78 to 86%** of the gap -->
| split | stage 2 | stage 1 + average interest | XGBoost | cheapest possible |
|---|---|---|---|---|
| val | **0.512** | 0.580 | 0.580 | 0.496 |
| test_time | **0.854** | 0.963 | 1.250 | 0.824 |
| gold | **0.580** | 0.686 | 0.690 | 0.563 |

The "cheapest possible" column is what you would pay if you knew the true labels, so the distance from it is the regret, and stage 2's exact run brings that down from 0.084 to 0.015 on val, from 0.139 to 0.030 on the time test and from 0.123 to 0.017 on gold. Harmful mail reached the inbox on 0.3 percent of val and 0.9 percent of the time test, wanted mail was quarantined or blocked on 0.1 and 0.4 percent, and agreement with Clef on intent stayed exactly where stage 1 left it, so the anchor held.

Two things surprised me. My plan had always been that the final action would be chosen in code from Kevra's intent and interest answers, because then changing a cost means editing a table instead of retraining, and on this run Kevra's own trained action beat that policy, 0.512 against 0.641 on val, because the interest answer is too quick to say "wanted" in exactly the places the table punishes it. And the table really does drive what it learns, so Kevra moves most marketing to promotions and puts harmful mail in quarantine rather than block, because the table charges both at zero for harmful mail and quarantine is cheaper when the intent is uncertain.

GRPO, run the same way, picked the same action as exact on 98 to 99.8 percent of emails and came out slightly worse, by 0.005 on val and 0.017 on the time test, both outside the noise on a paired bootstrap, and it let a little more harmful mail into the inbox, 1.4 percent against 0.9, although it never blocked wanted mail at all. I want to be fair to it, because the two runs didn't use the same action weight, but when the whole action space is five options, computing the expectation beats estimating it, and exact is the Kevra I'm keeping.

## So, does my cold email get through?

This was the whole point, so I went back to the exact run's predictions and looked at every email Clef called cold outreach and every email it called bulk spam.

<!-- table: The question I started with | **0** cold emails blocked, spam almost never in the inbox -->
| | val | test_time | gold |
|---|---|---|---|
| cold emails | 18 | 15 | 1 |
| to the inbox | 11 | 11 | 1 |
| to promotions | 7 | 4 | 0 |
| warned, quarantined or blocked | **0** | **0** | **0** |
| bulk spam reaching the inbox | 0.1% of 5,045 | 0 of 5 | 0 of 58 |

Not one cold email was warned, quarantined or blocked on any split, and bulk spam almost never reached the inbox, so on the small numbers there are, the answer to the question I started with is yes. Of the 34 cold emails in val and the time test, 23 went to the inbox and 11 to promotions, and that split is Kevra guessing, because nearly all of them come from first-contact senders whose interest is unknown, and the table charges nothing for promotions when I'm neutral and only 2 when I want the mail, so promotions is a cheap hedge. Thirty-four emails is a direction rather than a measurement, and I'd want a lot more cold outreach in the data before leaning on it.

## How I ran all of this without opening a browser

My laptop has no GPU and downloads at about 25 kilobytes a second on a good day, so none of this would have happened the normal way, and the way I actually worked turned out to be one of the most useful things I learned this week.

The usual way to train on Kaggle is a notebook in the browser, and if you have done it you know the pain, because the session times out after about forty minutes of you not touching it and takes your run with it. I got so tired of that I built a browser extension called Awake whose whole job was to keep the screen from sleeping so a training run would survive the night. Then I found the Kaggle API, and the browser dropped out of the loop completely.

The workflow became this. I plan the model and the architecture locally with Claude Code, write the training script on my laptop, and smoke test it on my data VM's CPU before spending any GPU time. The data goes up from the VM as private Kaggle datasets with `kaggle datasets create`, and Kaggle's own fast connection pulls the Qwen weights itself, which my connection never could. Then `kaggle kernels push` sends the script with its metadata, which GPU, which datasets, private, and it runs as a batch job on two T4s for up to twelve hours with nobody connected. A watcher polls `kaggle kernels status` in the background, Kaggle emails me when the run finishes, and `kaggle kernels output` pulls the predictions, metrics and weights back down to the VM for scoring. I don't need to be online at all, so I could start a six-hour training run, close the laptop, go about my day and come back to an email saying it's done. Every training run in this article ran that way, XGBoost, the encoder versions, the Kevra probes, the stage 1 full run, the held-out run and both stage 2 runs, and the Kevra runs each took four to six and a half hours.

A few things about the API that I learned the hard way. You get two batch GPU sessions at once, and a queued session counts against that. There's no cancel, only delete, and deleting a version stops it and throws away its output. The log stays empty until a run ends, so the run has to write its own progress into its output files. The machine you ask for isn't always the machine you get, and twice I asked for a P100 and got two T4s. And a training loop has to stop early enough to leave room for scoring and saving inside the session limit, so my trainers measure their scoring speed after a warm-up and stop training with that time plus 30 percent still on the clock.

Claude Code ran the whole loop with me, writing the parser, the exporters and the trainers, pushing and watching the runs, pulling the results back, scoring them and writing the records, and it labelled the gold set blind. Every Kaggle dataset that held my mail was private and was deleted, along with every kernel version that read it, once training was done.

## My gws fork, and why I keep one

I mentioned my fork of the Google Workspace CLI earlier, and I want to spend a moment on it, because it is the reason the mail export took an evening instead of a week, and because I think forks like this are a good habit. The branch I run is upstream `main` plus a set of changes I've offered back as pull requests, and the aim is to carry nothing for long, so when upstream merges something it drops out of my list. Here is what it does differently.

- **Named profiles.** Upstream keeps one login per config directory, so several accounts means several directories and a wrapper script for each, whereas in my fork one binary holds them all, `gws --profile work drive files list`, each with its own encrypted credentials and token cache. This is upstream PR #989 by @gfortaine, which I adopted and tested with three accounts, plus a `gws auth profiles` command of mine, and it's how both of my mailboxes came out through one tool.
- **Token cache tied to the credential.** Upstream kept serving a cached access token for up to an hour after a new login, which surfaced as `403 insufficient authentication scopes` straight after granting those scopes. Mine clears the cache on login and fingerprints each token with the credential that minted it.
- **Unlisted APIs.** Upstream's own error message tells you to use `<api>:<version>` for APIs that aren't built in, and then never implemented it, so in my fork `gws searchconsole:v1 sites list` and `gws youtube:v3 …` work, with the names validated before they go anywhere near a URL.
- **Gmail `+read` and `+code`.** Reading a mail used to take a list call, a get call and decoding base64 MIME parts by hand, so `gws gmail +read '<query>'` prints the newest matches as plain text, and `code=$(gws gmail +code 'from:…')` pulls a one-time code straight into a shell variable, which is how my agents sign into my own test accounts.
- **Drive and Docs helpers.** `+path` resolves a Drive path to an id, `+sync` mirrors a local folder to Drive keeping ids and share links stable, and `+write` and `+export` move documents between Markdown and Google Docs.
- **Meet, Calendar, Forms, Search Console, Analytics and YouTube helpers** for the things I do every week, pulling a call's transcript and notes, finding free slots across all my accounts, one-command search and GA4 reports, uploading videos.

## What I conclude

Judging what the sender wants and whether I want it as two separate questions works, and it works on a model small enough to run on one cheap GPU in about 150 milliseconds. Kevra's own action comes within 0.015 to 0.030 of the cheapest possible choice per email, where stage 1 with an average interest left 0.084 to 0.139, it let harmful mail into the inbox on under one percent of emails, and it never warned, quarantined or blocked a single cold email.

On reading intent, the 0.8B decision model beat the classic approaches exactly where it matters, on mail newer than anything it trained on, holding 95.5 percent where XGBoost and a fine-tuned encoder dropped to about 83, with harmful recall of 95.5 against about 65 and probabilities that stayed calibrated, and the held-out test says that lead doesn't come from recognising the dataset.

Two of my assumptions were wrong in ways I find useful. The trained action beat the policy in code, which I had planned as the main path, and the cost of that is that changing a cost now means a four and a half hour retrain rather than an edit. And on an action space this small, computing the expected cost exactly beat GRPO, so I would only reach for sampling when the expectation can't be written down.

Most importantly, on intent Kevra is a distillation of Clef, about 34 times smaller, agreeing with Clef on 97.4 percent of the gold set while Clef agrees with independent labels on 95.6, and it keeps my mail on my own machines.

## What is still broken

Intent comes from one teacher, so Kevra can approach Clef but never pass it, and Clef's consistent mistakes, like calling automated mail personal, are in the training labels. I only trained on the answers Clef was confident about, which threw away 28 percent of the mail and almost all of the hard cases, so every number here covers the mail Clef found easy, and real mail brings the hard cases back. The rare harmful classes are too thin, because impersonation had four training rows and is zero everywhere, extortion had fourteen, and malware is 65 percent on newer mail. Interest comes from one person with two inboxes, and for known senders the label is largely readable from the history line in the prompt, since only 18 first-contact emails in val and the time test had a known interest at all. Cold outreach is 299 rows in total. The cost table is still my draft. The gold labels are Claude's, read by me but not each confirmed. And on a CPU, Kevra takes two to four seconds an email.

The weights stay private, because they learned from my mail. The code, the pipeline and every record of every step are open at github.com/hallelx2/kevra, with an AGENTS.md and a skill that walk an agent through the whole thing on your own mailbox, and what I'd do next is fix Clef's automated-mail labels, generate training examples for the rare harmful intents and for cold outreach, set the final cost table, train a version on public data only so there is something I can release, and try the 2B model, which Qwen published sparse autoencoders for, so I could finally look inside it and see what it thinks a cold email is.
