"""Deduplication, near-duplicate clusters and splits (training-plan.md section 5).

    python -m mailrow.dedup ~/data/parsed ~/data/dataset

Steps, in order:

1. Quality drops: rows with no text and no attachment ('empty'), a whole mailbox in one cell
   ('multi_message'), unsent Gmail drafts ('draft').
2. Exact duplicates: rows with the same normalised subject + body. One row is kept, by source
   priority (Gmail, then raw corpora with headers, then Hugging Face, then AURA, then LLM-generated).
   Gmail rows are never dropped: each copy carries its own recipient labels.
3. Near-duplicate clusters: MinHash over word 5-grams, LSH with 16 bands of 8 rows (threshold
   about 0.7), each candidate checked against the bucket's representatives before joining.
   Campaign variants and newsletter templates end up in one cluster.
4. Copies across distributions: a row whose estimated Jaccard with a higher-priority row from a
   different source in its cluster is 0.9 or more is the same email in another dataset's copy
   (raw SpamAssassin vs the HF copy vs AURA's). The lower-priority copy is dropped.
5. Splits, assigned per cluster so a cluster never straddles two:
     gold          500 random received emails (250 Gmail, 250 public) for the author to hand-label
     gold_cluster  the rest of those emails' clusters: test only, not hand-labelled
     test_time     Nazario 2015 or later, the LLM-generated set, the newest 10% of each mailbox
     val / train   what remains, 10 / 90 by cluster, by a hash of the cluster id
   A cluster takes the strictest split of any of its members.
   Held-out-by-source runs use `cluster_families`: a run that holds out CEAS-08 tests on every
   cluster that touches the ceas08 family and trains on the rest.

Writes <out>/index.parquet (every parsed row: kept or the drop reason, groups, cluster, split)
and <out>/rows/split=<split>/*.parquet (kept rows, all columns, Gmail history joined).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool

import duckdb
import numpy as np
import pandas as pd

NUM_PERM, BANDS, ROWS = 128, 16, 8
NEAR, COPY = 0.7, 0.9
MIN_WORDS = 10           # below this, only exact matching (5-grams of a few words say nothing)
SEED = 20261124
GOLD_EACH = 250          # random received emails for the gold set, from Gmail and from public mail each
_P = np.uint64(4294967311)                     # prime just above 2^32
_rng = np.random.RandomState(SEED)
_A = _rng.randint(1, 2**31 - 1, size=NUM_PERM).astype(np.uint64)
_B = _rng.randint(0, 2**31 - 1, size=NUM_PERM).astype(np.uint64)

PRIORITY = [("gmail_", 0), ("spamassassin", 1), ("trec05", 1), ("nazario", 1), ("hf_seven/", 2), ("aura/", 3), ("llmgen/", 4)]
FAMILY = {
    "spamassassin": "spamassassin", "hf_seven/assassin": "spamassassin", "aura/spamassasin": "spamassassin",
    "trec05": "trec05", "hf_seven/trec-05": "trec05", "hf_seven/trec-06": "trec06",
    "hf_seven/trec-07": "trec07", "aura/trec_07": "trec07", "hf_seven/ceas-08": "ceas08", "aura/ceas_08": "ceas08",
    "hf_seven/enron": "enron", "hf_seven/ling": "ling", "nazario": "nazario", "aura/nazario": "nazario",
    "aura/nigerian_fraud": "nigerian", "llmgen/cn_phishing_email_dataset": "llmgen",
    "llmgen/gpt_phishing_email_dataset": "llmgen", "gmail_a": "gmail", "gmail_b": "gmail",
}
WORD_RE = re.compile(r"\w+")
MULTI_RE = re.compile(r"(?m)^(?:From|Subject): ")


def priority(source):
    return next((p for pre, p in PRIORITY if source.startswith(pre)), 9)


def family(source, label_family):
    if source in ("aura/nazario_5", "aura/nigerian_5"):   # AURA's mixes: their phishing / fraud halves are copies
        if label_family == "ham":
            return "aura_mixed_ham"
        return "nazario" if "nazario" in source else "nigerian"
    return FAMILY.get(source, source)


# ---- MinHash --------------------------------------------------------------------------------
def shingles(text):
    words = WORD_RE.findall(text.lower())[:3000]
    if len(words) < MIN_WORDS:
        return None
    return np.fromiter({zlib.crc32(" ".join(words[i:i + 5]).encode()) for i in range(len(words) - 4)}, dtype=np.uint64)


def signature(text):
    sh = shingles(text)
    if sh is None:
        return None
    return ((np.outer(_A, sh) + _B[:, None]) % _P).min(axis=1).astype(np.uint32)


def _sig_batch(texts):
    out = np.zeros((len(texts), NUM_PERM), dtype=np.uint32)
    ok = np.zeros(len(texts), dtype=bool)
    for i, t in enumerate(texts):
        s = signature(t)
        if s is not None:
            out[i], ok[i] = s, True
    return out, ok


def signatures(texts, workers):
    chunks = [texts[i:i + 5000] for i in range(0, len(texts), 5000)]
    with Pool(workers) as pool:
        parts = pool.map(_sig_batch, chunks)
    return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def jaccard(sigs, i, j):
    return float(np.mean(sigs[i] == sigs[j]))


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        p = self.p
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_clusters(sigs, ok, threshold=NEAR, full_pairs_upto=5000):
    """Union rows whose signatures share an LSH band and agree on >= threshold of positions.

    A bucket of up to `full_pairs_upto` rows is compared all against all, in chunks. A bigger bucket (a template
    sent thousands of times) keeps representatives: each member is compared with every representative,
    joins all it matches, and becomes a new one when it matches none, so a member is never left out
    because it resembled an ordinary member rather than the first one seen."""
    n = len(sigs)
    dsu = DSU(n)
    idx = np.flatnonzero(ok)
    for b in range(BANDS):
        band = np.ascontiguousarray(sigs[idx, b * ROWS:(b + 1) * ROWS])
        keys = band.view(np.dtype((np.void, band.dtype.itemsize * ROWS))).ravel()
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        ends = np.r_[starts[1:], len(sk)]
        multi = np.flatnonzero(ends - starts >= 2)
        print(f"  band {b + 1}/{BANDS}: {len(multi):,} shared buckets", flush=True)
        for s, e in zip(starts[multi], ends[multi]):
            members = idx[order[s:e]]
            if len(members) <= full_pairs_upto:
                M = sigs[members]
                step = max(1, 2_000_000 // (len(members) * NUM_PERM) + 1)
                for i0 in range(0, len(members), step):
                    sim = (M[i0:i0 + step, None, :] == M[None, :, :]).mean(axis=2) >= threshold
                    a, c = np.nonzero(sim)
                    for x, y in zip(a + i0, c):
                        if x < y:
                            dsu.union(members[x], members[y])
                continue
            reps = np.empty(0, dtype=np.int64)
            for m in members:
                if len(reps):
                    hits = reps[(sigs[reps] == sigs[m]).mean(axis=1) >= threshold]
                    for r in hits:
                        dsu.union(m, r)
                    if len(hits):
                        continue
                reps = np.append(reps, m)
    return np.array([dsu.find(i) for i in range(n)])


# ---- the pipeline -----------------------------------------------------------------------------
def load(parsed):
    con = duckdb.connect()
    df = con.execute(f"""
        select row_id, prov_source source, prov_label_family label_family, prov_content_sha256 h,
               coalesce(msg_subject,'') || ' ' || coalesce(msg_body,'') text,
               prov_sent_at sent_at, prov_year AS "year", coalesce(prov_file,'') AS file,
               coalesce(present_recipient,false) gmail, coalesce(rcpt_sent,false) sent, coalesce(rcpt_draft,false) draft,
               coalesce(att_count,0) att
        from read_parquet('{parsed}/*/part-*.parquet', union_by_name=true)
        order by row_id""").df()
    return df


def quality(df):
    reason = pd.Series("", index=df.index)
    words = df.text.str.count(r"\w+")
    reason[(words == 0) & (df.att == 0)] = "empty"
    multi = df.text.str.len().gt(20_000) & df.text.str.count(MULTI_RE.pattern).ge(10)
    reason[multi & (reason == "")] = "multi_message"
    reason[df.draft & (reason == "")] = "draft"
    return reason


def exact(df, reason):
    """-> exact group id per row (the kept row's row_id), and drop reasons for the extras. One sort, no loop."""
    short = df.text.str.len() - 1 < 30        # same rule as check_splits: subject + body under 30 characters
    live = (reason == "") & ~short
    d = df.loc[live, ["row_id", "h", "pri", "gmail"]].sort_values(["h", "pri", "row_id"])
    first = ~d.h.duplicated()
    keeper = d.row_id.where(first).ffill()            # sorted by h, so the first row of each h leads its group
    group = df.row_id.copy()
    group[d.index] = keeper.values
    extra = d.index[(~first).values & (~d.gmail).values]
    reason[extra] = "exact_duplicate"
    return group, reason


def run(parsed, out, workers):
    parsed, out = os.path.expanduser(parsed), os.path.expanduser(out)
    os.makedirs(out, exist_ok=True)
    df = load(parsed)
    n = len(df)
    print(f"{n:,} parsed rows", flush=True)
    df["family"] = [family(s, l) for s, l in zip(df.source, df.label_family)]
    df["pri"] = df.source.map(priority)
    reason = quality(df)
    print("quality drops:", reason.value_counts().to_dict(), flush=True)
    group, reason = exact(df, reason)
    df["exact_group"] = group
    print(f"exact duplicates dropped: {(reason == 'exact_duplicate').sum():,}", flush=True)

    # near-duplicates over one representative per exact group
    reps = df[(reason == "") & (df.row_id == df.exact_group)].index.to_numpy()
    sigs, ok = signatures(df.text.iloc[reps].tolist(), workers)
    print(f"signatures: {ok.sum():,} of {len(reps):,} representatives long enough for MinHash", flush=True)
    roots = near_clusters(sigs, ok)
    rep_cluster = pd.Series(df.row_id.iloc[reps[roots]].values, index=df.row_id.iloc[reps].values)
    df["cluster"] = df.exact_group.map(rep_cluster)
    df.loc[df.cluster.isna(), "cluster"] = df.row_id     # dropped rows: their own id
    # cluster id = smallest row_id in it, so ids don't depend on processing order
    df["cluster"] = df.groupby("cluster").row_id.transform("min")

    # copies of the same email in another distribution
    pos = {r: i for i, r in enumerate(reps)}
    reason = copies(df, reason, sigs, ok, pos)
    print(f"cross-dataset copies dropped: {(reason == 'copy_of_other_dataset').sum():,}", flush=True)
    df["drop_reason"] = reason
    df["kept"] = reason == ""

    split = assign_splits(df)
    df["split"] = split
    fam = df[df.kept].groupby("cluster").family.agg(lambda s: sorted(set(s)))
    df["cluster_families"] = df.cluster.map(fam)
    df["cluster_size"] = df.cluster.map(df[df.kept].groupby("cluster").size()).fillna(0).astype(int)
    labels = df[df.kept | (df.drop_reason == "exact_duplicate")].groupby("exact_group").label_family.agg(lambda s: sorted(set(x for x in s if x)))
    df["exact_group_labels"] = df.exact_group.map(labels)
    # a conflict is ham against anything harmful or unwanted; spam vs spam_or_phishing is just naming
    df["label_conflict"] = df.exact_group_labels.map(
        lambda v: isinstance(v, list) and "ham" in v and any(x not in ("ham", "gmail_spam") for x in v))

    cols = ["row_id", "source", "family", "label_family", "kept", "drop_reason", "exact_group", "exact_group_labels",
            "label_conflict", "cluster", "cluster_size", "cluster_families", "split", "sent", "sent_at"]
    df["cluster_families"] = df.cluster_families.map(lambda v: v if isinstance(v, list) else [])
    df["exact_group_labels"] = df.exact_group_labels.map(lambda v: v if isinstance(v, list) else [])
    index = df[cols]
    index.to_parquet(os.path.join(out, "index.parquet"), index=False)
    materialise(parsed, out)
    print(json.dumps(summary(index), indent=1, default=str))


def copies(df, reason, sigs, ok, pos):
    live = df[reason == ""]
    multi = live.groupby("cluster").source.nunique()
    cand = live[live.cluster.isin(multi[multi > 1].index)]
    by_group = df[reason == ""].groupby("exact_group").groups
    for cid, g in cand.groupby("cluster", sort=False):
        g = g.sort_values(["pri", "row_id"])
        g = g[g.row_id.values == g.exact_group.values]          # representatives carry the signatures
        rows = [i for i in g.index if i in pos and ok[pos[i]]]
        if len(rows) < 2:
            continue
        idx = np.array([pos[i] for i in rows])
        S = sigs[idx]
        src = g.loc[rows, "source"].values
        gm = g.loc[rows, "gmail"].values
        alive = np.ones(len(idx), dtype=bool)
        for k in range(1, len(idx)):
            if gm[k]:
                continue
            earlier = np.flatnonzero(alive[:k] & (src[:k] != src[k]))
            if not len(earlier):
                continue
            for c in range(0, len(earlier), 4096):
                part = earlier[c:c + 4096]
                if (np.mean(S[part] == S[k], axis=1) >= COPY).any():
                    alive[k] = False
                    break
            if not alive[k]:
                # the row and every exact duplicate it stood for go together
                members = [m for m in by_group.get(df.row_id[rows[k]], []) if reason[m] == ""]
                reason[members] = "copy_of_other_dataset"
    return reason


def _bucket(cluster_id, salt):
    return int(hashlib.sha256(f"{salt}:{cluster_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


RANK = {"gold": 0, "gold_cluster": 1, "test_time": 2, "val": 3, "train": 4}


def assign_splits(df):
    kept = df.kept
    row_split = pd.Series("train", index=df.index)
    # time holdout
    naz = df.family.eq("nazario") & (df.year.ge(2015) | df.file.str.match(r"phishing-20(1[5-9]|2\d)"))
    t = naz | df.family.eq("llmgen")
    for src in df.source[df.gmail].unique():
        m = (df.source == src) & kept & df.sent_at.notna()
        cut = df.loc[m, "sent_at"].quantile(0.9)
        t |= (df.source == src) & (df.sent_at >= cut)
    row_split[t] = "test_time"
    # gold: random received emails from clusters not already held out by time
    cl_time = set(df.cluster[t & kept])
    pool = df[kept & ~df.sent & ~df.cluster.isin(cl_time)]
    rng = np.random.RandomState(SEED)
    gm, pub = pool[pool.gmail], pool[~pool.gmail]
    gold = list(gm.sample(min(GOLD_EACH, len(gm)), random_state=rng).index)
    gold += list(pub.sample(min(GOLD_EACH, len(pub)), random_state=rng).index)
    row_split[gold] = "gold"
    gold_clusters = set(df.cluster[gold])
    # per cluster: strictest of members; gold mates become gold_cluster
    cl = pd.DataFrame({"cluster": df.cluster, "r": row_split.map(RANK)})[kept]
    strict = cl.groupby("cluster").r.min()
    out = df.cluster.map(strict).map({v: k for k, v in RANK.items()})
    out[df.cluster.isin(gold_clusters)] = "gold_cluster"
    out[gold] = "gold"
    rest = out.isin(["train"]) | out.isna()
    out[rest] = ["val" if _bucket(c, "val") < 0.10 else "train" for c in df.cluster[rest]]
    out[~kept] = ""
    return out


def materialise(parsed, out):
    import shutil
    rows = os.path.join(out, "rows")
    shutil.rmtree(rows, ignore_errors=True)
    con = duckdb.connect()
    con.execute(f"create view p as select * from read_parquet('{parsed}/*/part-*.parquet', union_by_name=true)")
    rec = sorted(f for f in os.popen(f"ls {parsed}/gmail_*/recipient.parquet 2>/dev/null").read().split())
    if rec:
        con.execute(f"create view h as select * from read_parquet({rec!r})")
        join, hcols = "left join h using (row_id)", ", h.* exclude (row_id)"
    else:
        join, hcols = "", ""
    con.execute(f"""copy (
        select p.*, i.family prov_family, i.exact_group, i.exact_group_labels, i.label_conflict, i.cluster, i.cluster_size,
               i.cluster_families, i.split {hcols}
        from p join read_parquet('{out}/index.parquet') i using (row_id) {join}
        where i.kept
    ) to '{rows}' (format parquet, compression zstd, partition_by (split), overwrite_or_ignore true)""")


def summary(index):
    k = index[index.kept]
    big = k.cluster.value_counts().head(10)
    return {
        "parsed": len(index), "kept": int(index.kept.sum()),
        "drops": index.drop_reason[index.drop_reason != ""].value_counts().to_dict(),
        "splits": k.split.value_counts().to_dict(),
        "clusters": int(k.cluster.nunique()),
        "largest_clusters": {c: [int(n), sorted(set(k.source[k.cluster == c]))] for c, n in big.items()},
        "label_conflicts_kept": int(k.label_conflict.sum()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("parsed", nargs="?", default="~/data/parsed")
    ap.add_argument("out", nargs="?", default="~/data/dataset")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    run(a.parsed, a.out, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
