# Deduplication and splits

`mailrow/dedup.py` turns the parsed rows into one deduplicated dataset with a split on every row, following `training-plan.md` section 5. It runs on the VM.

```
python -m mailrow.dedup ~/data/parsed ~/data/dataset         # index.parquet + rows/split=<split>/
python -m mailrow.check_splits ~/data/parsed ~/data/dataset  # counts, straddles, time holdout, leakage audit -> report.md
```

## What gets dropped

| Reason | Rule |
|---|---|
| `empty` | no words in subject or body, and no attachment |
| `multi_message` | a whole mailbox in one cell (over 20,000 characters, ten or more `From:` / `Subject:` lines) |
| `draft` | an unsent Gmail draft |
| `exact_duplicate` | same normalised subject and body as a kept row |
| `copy_of_other_dataset` | the same email in another dataset's copy: estimated Jaccard 0.9 or more with a higher-priority row from a different source in the same cluster |

When copies collide, the row kept is the one with the most information: Gmail, then the raw corpora with headers (SpamAssassin, TREC 2005, Nazario), then the Hugging Face tables, then AURA, then the LLM-generated set. Gmail rows are never dropped as duplicates, because each copy carries its own recipient labels. They share a cluster instead.

When exact copies carry different source labels (one dataset says ham, another spam), the kept row records all of them in `exact_group_labels` and sets `label_conflict`.

## Near-duplicate clusters

MinHash with 128 permutations over word 5-grams of the scrubbed subject and body, and LSH with 16 bands of 8 rows (threshold about 0.7). A candidate joins a cluster only after its estimated Jaccard with that bucket's representative is checked. Texts under ten words get no MinHash and match only exactly. Spam campaigns and newsletter templates end up as one cluster each. The cluster id is the smallest row id in it, so ids don't depend on processing order.

## Splits

Each cluster goes to one split as a whole. A cluster takes the strictest split of any of its members.

| Split | What |
|---|---|
| `gold` | 500 random received emails, 250 from Gmail and 250 from public mail, for the author to hand-label. The plan's other ~500 (about 50 per intent) are picked after the Clef run, from test rows, since they need intent labels to find. |
| `gold_cluster` | the rest of the gold emails' clusters. Test only, not hand-labelled. |
| `test_time` | Nazario 2015 or later, the LLM-generated set, and the newest 10% of each mailbox |
| `val` | 10% of the remaining clusters, chosen by a hash of the cluster id |
| `train` | the rest |

Held out by source isn't a fixed split. It's a choice per training run. Every row carries `cluster_families`, the corpus families its cluster touches. A run that holds out CEAS-08 trains on clusters that don't touch `ceas08` and tests on those that do. A CEAS email that is a near-copy of a TREC one then can't leak into training.

## How it's checked

`check_splits` fails when:

- the index doesn't hold every parsed row exactly once, or the materialised rows differ from the kept set
- a cluster or an exact text sits in more than one of train, val and test
- a row the plan holds out by time is outside test
- an independent leakage audit finds near-duplicates of test rows in train or val. It recomputes MinHash for 5,000 test rows and every train and val row, without using the clusters, and fails above 0.1%.

The tests (`tests/test_dedup.py`) run the whole pipeline on a small synthetic corpus: a raw email and its table copy, an exact duplicate across HF and AURA, a six-email campaign, Gmail exact duplicates, a draft, an empty message, and Nazario mail on both sides of 2015.
