# Parser

`mailrow/` turns every email, from any source, into one row with every feature group, presence flags and provenance. The same code reads raw RFC 822 mail (Gmail, SpamAssassin, TREC 2005, Nazario) and table-form datasets (the seven Hugging Face sources, AURA, the LLM-generated set). Table rows are first rebuilt as a minimal message, so they go through the exact same functions. Their presence flags then say which groups they never had.

It runs on the data VM (`training-plan.md` section 9), next to the raw mail and the hashing key.

```
python -m mailrow.run --out ~/data/parsed          # every source, in parallel
python -m mailrow.recipient ~/data/parsed          # Gmail: history with each sender, replies
python -m mailrow.check ~/data/parsed              # counts, coverage, privacy scan -> report.md
python -m pytest                                   # synthetic tests, no real mail
```

## What a row holds

| Prefix | Group | Examples |
|---|---|---|
| `prov_` | provenance | source, source id, original label and label family, sent time, year, content hash, filter headers removed, parse errors |
| `who_` | is the sender who they claim to be | display name names a brand the address doesn't own, lookalike domain (typo, homoglyph, punycode, brand plus words, brand as a subdomain), Return-Path / Reply-To / Message-ID domain differs, free mail claiming a brand, domain popularity rank |
| `path_` | where it came from | hops, first public IP (hashed), its country and network, private hops, transit time, hops out of order, Date timezone, Date against the first hop |
| `links_` | where the links go | count, distinct domains, link text shows one domain and goes to another, shorteners, raw-IP links, odd ports, `user@host` URLs, punycode, lookalikes, unranked domains, links off the sender's domain |
| `att_` | what is attached | count, extensions, real type from the bytes, declared type, double extensions, executables, macro-capable files, archives, encrypted zips, archives holding scripts, HTML attachments, type mismatches |
| `form_` | how it is built | plain / HTML / both, hidden text (a short preview line is counted apart from the rest), tiny and white text, tracking pixels, image-only mail, HTML forms and password boxes, scripts, mixed-script words, zero-width characters, language, subject shape |
| `bulk_` | is it sent at scale | List-Unsubscribe (and one-click), List-Id, Precedence, the bulk-sending service, mailer family |
| `heldback_auth_` | SPF, DKIM, DMARC, ARC | stored, **not a feature** for now (`feature-inventory.md` section 3) |
| `msg_` | the text | subject and body, scrubbed |
| `rcpt_` | the recipient's own actions (Gmail) | unread, starred, important, spam, trash, sent, category, user labels. **Labels, not features.** |
| `hist_` | recipient's history with the sender (Gmail, second pass) | earlier messages from this sender, the share read, replied to and in Spam, whether the author wrote to them first |
| `present_` | which groups the row has | `present_path` false for every table row, so "no path" is never read as a signal |

The full list of columns and their types is `mailrow/schema.json`.

## Privacy

Applied to every source the same way, so the text style never shows which source a row came from:

- Email addresses become `u_<hash>@<domain>`. The local part is always hashed.
- Domains stay readable only when they are public: brands, free mail, shorteners, bulk-sending services, or in Tranco's top 100,000. Every other domain becomes `d_<hash>`.
- IPs become `ip_<hash>`. Country and network are looked up first, so they survive.
- URLs in the text keep their domain (under the rule above) and the readable words of their path (`/login/verify`). Long ids, numbers and query values are dropped.
- The recipient's own name, taken from the To and Cc headers, becomes `<recipient>`.
- The hash is keyed. The key lives only on the VM (`~/.gmailcreds/hash_key`, readable by its owner), so a hash can't be reversed or matched from outside.

`mailrow.check` scans every text and list column of every row for an unhashed address or an IPv4 address. It fails on any hit in a Gmail row. Public rows are reported, not failed: their addresses are already public, and the count shows how well the scrubbing works.

## Filter verdicts

Headers that a receiving filter or a mail client wrote are removed before any feature is computed. That covers `X-Spam-*`, `X-Virus-*`, Microsoft and Proofpoint anti-spam headers, `X-Gmail-Labels`, `Status` and `X-Keywords`. Their names are kept in `prov_stripped_headers`. When SpamAssassin wrapped a spam in a report and attached the original, the original is parsed instead, and `prov_unwrapped_filter_report` is set.

## Reference data on the VM

Kept in `~/data/ref`, not in the repo:

| File | What it gives | Note |
|---|---|---|
| `top-1m.csv` | Tranco popularity rank | a 2026 list, so a 2002 domain's rank is anachronistic |
| `dbip-country.mmdb`, `dbip-asn.mmdb` | country and network of the origin IP | DB-IP lite, CC-BY 4.0, credit in the write-up. A 2026 database applied to 2002 IPs is anachronistic too. |
| `lid.176.ftz` | language | fastText language identification |

Each lookup is optional. Without the files, the tests still run, and those features come out empty.
