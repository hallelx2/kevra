# Intent codebook

The definitions every label in this project is judged against: by Clef, by the author when hand-checking, and by the trained model. If two people read the same email and this codebook, they should pick the same label. Where they don't, the codebook gets fixed, not the label.

Three things are labelled separately:

1. **Sender intent**: what the sender wants. A property of the email.
2. **Bulk**: whether it was sent to many people at once. A property of how it was sent.
3. **Recipient interest**: whether this person wants it. A property of the person.

Intent never depends on whether the recipient wanted the email. A newsletter the reader hates is still marketing. A cold pitch the reader loved is still cold outreach.

## 1. Sender intent

### How to pick

Read the email and ask: **what does the sender want the reader to do, and would doing it hurt the reader?** Go through the questions in order and stop at the first yes.

1. Does it want the reader to **open, enable or run a file**, or download one from a link, and is the file the danger? → **Malware delivery**
2. Does it want the reader to **enter a password, code or card details** on a page that pretends to be a real service? → **Credential phishing**
3. Does it **pretend to be a specific person or business the reader deals with** (their boss, a colleague, a supplier) to get money, gift cards, data or a change of bank details? → **Impersonation**
4. Does it **threaten harm unless the reader pays** (leaked photos, hacked account, published secrets)? → **Extortion**
5. Does it promise **a large sum in exchange for a small fee, bank details or help moving money** (inheritance, lottery, stranded official, trapped funds)? → **Advance-fee fraud**
6. Is it **triggered by something the reader did or owns** (a purchase, a sign-in, an account, a booking)? → **Transactional**
7. Is it from **an organisation the reader has a relationship with**, sent to its list (news, offers, updates)? → **Marketing**
8. Is it **the same message sent to many people who never asked for it**, selling or promoting something? → **Bulk unsolicited**
9. Is it **written to this one reader by a stranger** with a real offer or request? → **Cold outreach**
10. Otherwise, is it **correspondence from someone the reader knows**, or real individual correspondence? → **Personal or work**

If none fits, or the email is too broken or short to tell, the labeler answers **unclear**. Unclear rows go to the author and are never used as a training target.

The order puts the harmful intents first on purpose. An email that is both a "transactional" receipt and a link to a fake login page is phishing.

### The ten intents

#### Personal or work · harmless

Correspondence between people who know each other, or real one-to-one correspondence in an existing relationship.

- **Includes:** colleagues, friends, family, a client you work with, a reply to something you sent, a recruiter you are already talking to, a group thread among people who know each other.
- **Excludes:** the first message from a stranger (cold outreach), automated notices (transactional).
- **Signals:** prior thread, reply headers (`In-Reply-To`, `References`), informal tone, names both sides know.

#### Cold outreach · harmless

A stranger writing to this one reader with a real offer or request. The project is built around this intent.

- **Includes:** a sales intro, a job or freelance pitch, a partnership or collaboration ask, a request for an interview or a quote, a founder emailing a potential customer, a researcher asking for data.
- **Excludes:** the same text sent to thousands (bulk unsolicited), anything that hides who the sender is or asks for credentials or fees (one of the harmful intents), a reply in an ongoing conversation (personal or work).
- **Signals:** no prior thread, written to one named person, a real identifiable sender with a real domain, a specific reason for writing to this reader, no `List-Unsubscribe`, or one from a sales tool sending one by one.
- **Hard boundary with bulk unsolicited:** personalisation alone does not make it one to one. Mail-merge with `{first_name}` across a scraped list is bulk. The test is whether the message is about *this* reader (their work, their company, something they did) or would read the same to anyone.

#### Transactional · harmless

Automatic mail caused by something the reader did or has.

- **Includes:** receipts, invoices for real purchases, shipping updates, one-time codes, password resets the reader asked for, sign-in alerts, booking confirmations, account statements, calendar invites from a known system.
- **Excludes:** a "receipt" for something never bought with a link to "dispute" it (phishing), promotional content inside a transactional wrapper where the promotion is the point (marketing).
- **Signals:** order or account numbers, sent from the service's own domain, no unsubscribe or a mandatory one.

#### Marketing · harmless

An organisation the reader has a relationship with, writing to its list.

- **Includes:** newsletters, promotions and discounts, product launches, event announcements, digests from a platform the reader uses.
- **Excludes:** mail from an organisation the reader never dealt with (bulk unsolicited), anything that disguises who it is from.
- **Signals:** a recognisable brand on its own domain, `List-Unsubscribe`, a known sending service, consistent branding.
- **Hard boundary with bulk unsolicited:** in public data we can't see whether the reader signed up. Rule: a real, named, identifiable organisation sending openly → marketing. An anonymous, disguised or throwaway sender, misleading subject lines, or a product unrelated to any visible relationship → bulk unsolicited. In Gmail data, a past purchase or account from that sender settles it as marketing.

#### Bulk unsolicited · harmless (unwanted, not dangerous)

The same promotional message sent to many people who never asked for it. Classic spam.

- **Includes:** pills, replica goods, SEO and web-design blasts, "make money from home", stock pumps, adult content ads, dating ads, scraped-list sales blasts.
- **Excludes:** anything trying to steal credentials, money through fraud, or install software (harmful intents). Being annoying is not harmful.
- **Signals:** a sender that does not match the brand, many recipients or undisclosed recipients, misleading subject, obfuscated text, throwaway domains.

#### Credential phishing · harmful

Pretends to be a real service so the reader enters a password, code or payment card.

- **Includes:** "verify your account", "your mailbox is full", fake bank, PayPal, Microsoft, Apple, DHL or tax-office notices, fake document-share pages, fake invoice "view" links that lead to a login.
- **Excludes:** a real password reset the reader asked for (transactional), a request for money with no fake login (impersonation or advance-fee).
- **Signals:** link text naming one domain and pointing at another, lookalike domains, urgency, threats of closure, a login form behind the link.

#### Advance-fee fraud · harmful

Promises a large sum in exchange for a small fee, bank details or help moving money.

- **Includes:** 419 letters, inheritance and next-of-kin claims, lottery and prize wins, stranded diplomats or soldiers, "trapped funds", fake grants and loans needing a processing fee, romance scams asking for money.
- **Excludes:** extortion (threat, not promise), impersonation of someone the reader knows.
- **Signals:** large sums in words and figures, request for confidentiality, a free-mail reply address, formal but unusual English, titles (Barrister, Dr, Prince).

#### Malware delivery · harmful

The payload is a file: an attachment or a download the reader is pushed to open.

- **Includes:** "open the attached invoice", zipped or password-protected attachments, macro documents asking to "enable content", `.exe`, `.js`, `.iso`, `.html` attachments, links to download "your document" as an executable.
- **Excludes:** a link to a fake login page (credential phishing), even if called "document".
- **Signals:** double extensions (`invoice.pdf.exe`), archive attachments with a password in the body, mismatched file type, generic "see attached".

#### Impersonation · harmful

Pretends to be a specific person or business the reader deals with, to get money, gift cards, data or a change of payment details. Also called business email compromise.

- **Includes:** fake CEO asking for an urgent transfer or gift cards, fake supplier announcing new bank details, fake HR asking for payroll changes, a fake colleague asking for a "quick favour".
- **Excludes:** fake brand login pages (credential phishing), strangers promising money (advance-fee).
- **Signals:** display name of a known person on an outside address, `Reply-To` going elsewhere, urgency plus secrecy, payment-detail changes, no link or attachment at all.

#### Extortion · harmful

Threatens harm unless the reader pays.

- **Includes:** sextortion ("I recorded you through your webcam"), "I hacked your account" with an old password as proof, threats to publish data, DDoS or reputation threats, ransom demands.
- **Excludes:** a fake "account will be closed" notice used to get a login (credential phishing).
- **Signals:** a crypto wallet address, a deadline, a threat, sometimes the reader's own old password or email in the subject.

## 2. Bulk

**Yes** if the same message went to many recipients: a mailing list, a newsletter, a campaign, a blast. **No** if it was written for or sent to this reader alone, including automated one-to-one mail like a receipt.

Bulk is a fact about sending, never a verdict. Marketing is bulk and fine. Cold outreach from a sales tool that sends one at a time with real personalisation is not bulk.

Signals: `List-Unsubscribe`, `List-Id`, `Precedence: bulk`, bulk-sending services, undisclosed recipients, identical copies across the corpus (near-duplicate clusters).

## 3. Recipient interest

Only judged on the author's mailboxes. Public data has no recipient.

| Label | Meaning | Evidence, strongest first |
|---|---|---|
| **Wanted** | The reader wants mail like this from this sender | replied, rescued from Spam, starred, a filter or label for the sender, important, usually read from this sender |
| **Neutral** | The reader doesn't mind it but doesn't act on it | read sometimes, never replied, never reported |
| **Unwanted** | The reader would rather not get it | reported as spam, unsubscribed, deleted unread, left unread across most past mail from this sender |

Rules:

- The reader's own actions beat Gmail's guesses. A message Gmail put in Spam that the reader moved back is **wanted**.
- Judge per sender over time, not one message. One unread email says little. Two hundred unread emails from the same sender say a lot.
- Unread alone is weak evidence. The second Gmail has 20,007 of 22,566 messages unread, so unread is the default state there, not a choice.
- If there is no history with a sender (first contact, which includes every cold email), interest is **unknown** and the model has to estimate it.

## 4. The action, for reference

Intent and interest together decide the action. The full cost table is in `training-plan.md`.

| | Wanted | Neutral | Unwanted |
|---|---|---|---|
| Harmless, one to one (personal, cold outreach, transactional) | inbox | inbox | promotions or digest |
| Harmless, bulk (marketing, bulk unsolicited) | inbox | promotions or digest | promotions or digest |
| Harmful, low confidence | warn | warn | quarantine |
| Harmful, high confidence | quarantine | block | block |

Harmful mail the reader "wants" (for example, someone who replied to a 419 letter) is still never delivered unmarked. Wanting it doesn't make it safe.

## 5. How the codebook is used

- **Clef:** each intent's definition and its "excludes" become the criteria of one Choice question with eleven options (the ten intents plus unclear). Bulk is a Noul question.
- **The author:** reads this file when checking Clef's labels. Disagreements are logged with the email ID, both labels and the line of the codebook each relied on.
- **Changes:** when a disagreement shows the codebook is unclear, the definition is fixed here, the change is dated below, and the affected rows are relabelled.

## Change log

- 24 Nov 2026: first version, ten intents with cold outreach added.
