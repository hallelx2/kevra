"""Dedup and splits on a small synthetic corpus, run end to end through the real pipeline."""
import random
from datetime import datetime, timedelta, timezone

import duckdb
import pyarrow.parquet as pq
import pytest

from mailrow import dedup
from mailrow.context import Context
from mailrow.message import build_row, from_fields, parse_bytes
from mailrow.run import _table

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
VOCAB = [f"w{i}" for i in range(3000)]


def text(seed, n=120):
    r = random.Random(seed)
    return " ".join(r.choice(VOCAB) for _ in range(n))


def variant(base, k, seed):
    """base with k words swapped: 1 word in 120 keeps 5-gram Jaccard about 0.92, 2 words about 0.84"""
    words = base.split()
    r = random.Random(seed)
    for i in r.sample(range(len(words)), k):
        words[i] = "zz" + str(r.randint(0, 10**6))
    return " ".join(words)


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    return Context(ref_dir=str(tmp_path_factory.mktemp("noref")), key=b"test-key")


def raw_row(ctx, source, sid, body, *, when=T0, gmail=False, label="ham", extra=None, subject="s"):
    raw = f"From: a{sid}@x.example\nTo: b@y.example\nSubject: {subject}\nDate: {when:%a, %d %b %Y %H:%M:%S +0000}\n\n{body}".encode()
    ex = dict(extra or {})
    if gmail:
        ex.update({"present_recipient": True, "rcpt_sent": False, "rcpt_draft": ex.get("rcpt_draft", False), "prov_thread_id": sid})
    return build_row(parse_bytes(raw), ctx, source=source, source_id=sid, label_family=label, sent_at=when, extra=ex)


def table_row(ctx, source, sid, body, label="ham"):
    m, w = from_fields(subject="s", body=body)
    return build_row(m, ctx, source=source, source_id=sid, label_family=label, sent_at=w, structured=False)


@pytest.fixture(scope="module")
def built(ctx, tmp_path_factory):
    root = tmp_path_factory.mktemp("parsed")
    rows = {}
    sa = text(1)
    rows["spamassassin"] = [raw_row(ctx, "spamassassin", "sa1", sa, label="spam")]
    rows["hf_seven"] = [table_row(ctx, "hf_seven/assassin", "hf1", sa + " unsubscribe", "spam_or_phishing"),   # copy of sa1, a footer word apart
                        table_row(ctx, "hf_seven/ceas-08", "c1", text(2), "spam_or_phishing")]
    rows["aura"] = [table_row(ctx, "aura/ceas_08", "a1", text(2), "spam_or_phishing")]                         # exact dup of c1
    camp = text(3)
    rows["trec05"] = [raw_row(ctx, "trec05", f"t{i}", variant(camp, 1, i), label="spam") for i in range(6)]   # one campaign
    rows["nazario"] = [raw_row(ctx, "nazario", "n2016", text(4), when=datetime(2016, 5, 1, tzinfo=timezone.utc), label="phishing"),
                       raw_row(ctx, "nazario", "n2005", text(5), when=datetime(2005, 5, 1, tzinfo=timezone.utc), label="phishing")]
    news = text(6)
    rows["gmail_a"] = [raw_row(ctx, "gmail_a", f"g{i}", text(100 + i), when=T0 + timedelta(days=i), gmail=True) for i in range(40)]
    rows["gmail_a"] += [raw_row(ctx, "gmail_a", "dupA", news, when=T0 + timedelta(days=1), gmail=True),
                        raw_row(ctx, "gmail_a", "dupB", news, when=T0 + timedelta(days=2), gmail=True),
                        raw_row(ctx, "gmail_a", "draft1", text(7), gmail=True, extra={"rcpt_draft": True}),
                        raw_row(ctx, "gmail_a", "empty1", "", gmail=True, subject="")]
    rows["pub"] = [table_row(ctx, "hf_seven/enron", f"e{i}", text(200 + i)) for i in range(40)]
    for src, rs in rows.items():
        d = root / src
        d.mkdir()
        pq.write_table(_table(rs), d / "part-00000.parquet")
    out = tmp_path_factory.mktemp("dataset")
    dedup.GOLD_EACH = 5
    dedup.run(str(root), str(out), workers=2)
    idx = duckdb.sql(f"select * from '{out}/index.parquet'").df().set_index("row_id")
    return idx, out


def test_drops(built):
    idx, _ = built
    assert idx.loc["hf_seven/assassin:hf1", "drop_reason"] == "copy_of_other_dataset"
    assert idx.loc["spamassassin:sa1", "kept"]
    assert idx.loc["aura/ceas_08:a1", "drop_reason"] == "exact_duplicate"     # HF outranks AURA
    assert idx.loc["hf_seven/ceas-08:c1", "kept"]
    assert idx.loc["gmail_a:dupA", "kept"] and idx.loc["gmail_a:dupB", "kept"]   # Gmail copies keep their own labels
    assert idx.loc["gmail_a:draft1", "drop_reason"] == "draft"
    assert idx.loc["gmail_a:empty1", "drop_reason"] == "empty"


def test_clusters_hold_campaigns_and_never_straddle_splits(built):
    idx, _ = built
    group = {"train": "train", "val": "val", "gold": "test", "gold_cluster": "test", "test_time": "test"}
    camp = idx.loc[[f"trec05:t{i}" for i in range(6)]]
    assert camp.cluster.nunique() == 1 and camp.split.map(group).nunique() == 1
    kept = idx[idx.kept]
    assert (kept.assign(g=kept.split.map(group)).groupby("cluster").g.nunique() == 1).all()
    assert idx.loc["gmail_a:dupA", "cluster"] == idx.loc["gmail_a:dupB", "cluster"]


def test_time_holdout_and_gold(built):
    idx, _ = built
    assert idx.loc["nazario:n2016", "split"] == "test_time"
    assert idx.loc["nazario:n2005", "split"] != "test_time"
    g = idx[idx.source == "gmail_a"].copy()
    newest = g[g.kept].sort_values("sent_at").tail(4)
    assert (newest.split == "test_time").all()
    assert (idx.split == "gold").sum() == 10


def test_rows_materialised_once(built):
    idx, out = built
    n = duckdb.connect().execute(f"select count(*), count(distinct row_id) from read_parquet('{out}/rows/*/*.parquet', hive_partitioning=true)").fetchone()
    assert n[0] == n[1] == idx.kept.sum()
