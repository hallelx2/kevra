# Why this project

A working draft of the story behind the project, in the author's voice. It feeds the README and the write-up.

## The problem

I send a lot of cold emails. Every time one lands in spam, someone never gets the chance to decide whether what I'm offering is useful to them. I never see it bounce. It just disappears, and the person on the other end doesn't even know it existed.

Spam filters judge the message. A cold email and a spam blast can look alike on the surface: a stranger, an offer, a link. But one is a person writing to another person, and the other is a machine writing to a million.

## The idea

Whether an email belongs in the inbox comes down to two things:

1. **What the sender wants.** Is this a colleague, a receipt, a newsletter, a cold pitch, or someone trying to steal a password? That is the same whoever receives it.
2. **Whether the recipient wants it.** The same newsletter is wanted by one person and junk to another. The same cold pitch is a lucky break for one person and noise for the next.

The decision (inbox, promotions, warn, quarantine, block) comes from both. Blocking is only for mail that means harm. Mail that is harmless but unwanted gets moved down, never thrown away. A cold email is never blocked. It reaches the inbox or not depending on whether the person is likely to want it.

## The data

I built the model on my own mailboxes, because they are the only data with a real person on the receiving end. They show what I read, what I reply to, what I ignore and what I star.

A personal mailbox is short on the bad stuff, though. Gmail deletes spam after 30 days, so out of 102,385 messages only 70 are spam. I rarely get phishing or fraud at all. So I added public datasets to cover what my inbox can't: phishing, advance-fee fraud and classic spam, with full headers where I can get them.

Public sets were picked for what they add, not for size. Sets that would teach the model the wrong thing (preprocessed text, resampled classes, duplicates of other sets) were left out. The full list and reasons are in `dataset-breakdown.md`.

## Privacy

My mail holds other people's addresses and private conversations. I process it on my laptop and on one cloud machine in my own Google Cloud project, which gets deleted when the data work is done. Addresses and IPs are hashed before anything goes to a labeler or a training run, and the mail itself is never published. The model, the code and the results are what get shared.

## What I expect to find out

- Whether a model that sees intent and interest separately can let cold outreach through without letting spam through with it.
- Where it falls short, and what data would fix it. The known gaps are harmful types with no labels (malware, impersonation, extortion), interest learned from one person, and labelled data that is mostly from 1999 to 2008.

## What it is and isn't

Nobody can hand-label 240,000 emails, so a bigger model labels what each email is trying to do. I use Clef, Cloudflare's 27B decision model. On intent, my small model is learning Clef's judgement. That part is distillation, and I say so.

It isn't all of the project. Whether I want an email comes from what I actually did with it, and Clef never sees that. What to do with an email comes from my own costs: blocking a real email is worse than letting a newsletter through. And every result is checked against emails I labelled myself, not against Clef. If my model matches Clef on those, that's a model a fraction of the size that runs on my laptop and never sends my mail anywhere. If it beats Clef on intent, the credit goes to the emails I corrected.
