"""Metrics, the feature boundary, and an end-to-end baseline run on a small synthetic curated set."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from mailrow import metrics
from mailrow.features import Featurizer, input_columns

pytest.importorskip("xgboost")
pytest.importorskip("sklearn")

from mailrow import baseline  # noqa: E402


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.7, 0.3]])
    s = metrics.summary(y, p, ["a", "b"], harmful=("b",))
    assert s["accuracy"] == 0.75
    assert s["harmful_recall"] == 0.5 and s["harmless_called_harmful"] == 0.0
    assert s["per_class"]["b"]["precision"] == 1.0 and s["per_class"]["b"]["recall"] == 0.5
    # a class missing from y is left out of macro-F1 rather than scored as zero
    assert metrics.macro_f1(np.array([0, 0]), np.array([0, 0]), 3) == 1.0
    assert abs(metrics.brier(y, p) - np.mean([0.02, 0.32, 0.08, 0.98])) < 1e-9


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    right = rng.random(4000) < 0.7                     # 70% right, but always 99% sure
    pred = np.where(right, y, 1 - y)
    p = np.where(pred[:, None] == np.arange(2), 0.99, 0.01)
    t = metrics.temperature(y, p)
    assert t > 1
    assert metrics.ece(y, metrics.scale(p, t)) < 0.05 < metrics.ece(y, p)


def test_never_inputs():
    cols = ["who_from_freemail", "who_from_address", "rcpt_spam", "prov_source", "heldback_auth_spf",
            "label_intent", "cluster", "present_links", "hist_prior_from_sender", "path_origin_ip", "msg_body"]
    assert input_columns(cols) == ["who_from_freemail", "present_links", "hist_prior_from_sender"]
    assert input_columns(cols, "presence") == ["present_links"]


def _curated(tmp_path, n=600):
    rng = np.random.default_rng(1)
    words = {"credential_phishing": "verify your account password now", "marketing": "big sale discount offer today",
             "personal_or_work": "lunch meeting tomorrow see you", "advance_fee_fraud": "million dollars inheritance transfer"}
    rows = []
    for i in range(n):
        intent = list(words)[i % 4]
        rows.append(dict(row_id=str(i), split="train" if i < 400 else ["val", "test_time", "gold"][i % 3],
            msg_subject=f"hello {i}", msg_body=words[intent] + " " + " ".join(rng.choice(["a", "b", "c"], 5)),
            who_from_freemail=bool(i % 2), who_display_brands=["paypal"] if intent == "credential_phishing" else [],
            who_lookalike_kind=None, links_count=int(intent == "credential_phishing") * 2, present_links=True,
            hist_prior_from_sender=None if i % 3 else 2, rcpt_spam=intent == "credential_phishing",
            prov_source="x", prov_family="nazario" if i % 2 else "spamassassin",
            label_intent=intent, label_bulk_p=0.9 if intent == "marketing" else 0.1))
    d = tmp_path / "curated" / "rows"
    df = pd.DataFrame(rows)
    for s, g in df.groupby("split"):
        (d / f"split={s}").mkdir(parents=True)
        g.drop(columns="split").to_parquet(d / f"split={s}" / "part-0.parquet", index=False)
    return str(tmp_path / "curated")


def test_featurizer_keeps_missing_apart_from_zero(tmp_path):
    df = baseline.load(_curated(tmp_path))
    f = Featurizer(min_df=1).fit(df)
    X = f.transform(df.set_index("row_id").loc[["0", "1"]].reset_index())
    j = f.names().index("hist_prior_from_sender")
    stored = lambda r: j in X.indices[X.indptr[r]:X.indptr[r + 1]]  # noqa: E731
    assert stored(0) and X[0, j] == 2          # row 0 has a value
    assert not stored(1)                         # row 1 is missing: not stored, so XGBoost sees missing
    assert not any(n.startswith(("rcpt_", "prov_")) or "rcpt_spam" in n for n in f.names())
    assert "tok:who_display_brands=paypal" in f.names()


def test_baseline_end_to_end(tmp_path):
    cur, out = _curated(tmp_path), str(tmp_path / "out")
    assert baseline.main([cur, out, "--rounds", "40", "--min-df", "1", "--threads", "2"]) == 0
    m = json.load(open(os.path.join(out, "intent", "metrics.json")))
    assert m["splits"]["val"]["accuracy"] > 0.95                 # the words give the intent away
    assert m["splits"]["test_time"]["harmful_recall"] > 0.95
    pres = json.load(open(os.path.join(out, "presence", "metrics.json")))
    assert pres["splits"]["val"]["accuracy"] < 0.5               # presence flags carry nothing here
    p = pd.read_parquet(os.path.join(out, "intent", "preds.parquet"))
    assert set(p.split) == {"val", "test_time", "gold"} and np.allclose(p.filter(like="p_").sum(axis=1), 1, atol=1e-5)
    rep = open(os.path.join(out, "report.md")).read()
    assert "## source" in rep and "## bulk" in rep and "agreement with Clef" in rep


def test_limit_keeps_split(tmp_path):
    df = baseline.load(_curated(tmp_path), limit=50)
    assert set(df.split) == {"train", "val", "test_time", "gold"} and (df.split.value_counts() == 50).all()


def test_load_column_null_in_one_split(tmp_path):
    """A column that is all-null in one split (saved as type null) and true/false in another still loads."""
    d = tmp_path / "c" / "rows"
    (d / "split=train").mkdir(parents=True)
    (d / "split=gold").mkdir(parents=True)
    pd.DataFrame({"row_id": ["1", "2"], "flag": [True, False]}).to_parquet(d / "split=train" / "part-0.parquet")
    pd.DataFrame({"row_id": ["3"], "flag": [None]}).to_parquet(d / "split=gold" / "part-0.parquet")
    df = baseline.load(str(tmp_path / "c"))
    assert sorted(df.split) == ["gold", "train", "train"] and df.flag.isna().sum() == 1


def test_degenerate_run_fails_loudly(tmp_path, monkeypatch):
    """A model that stops at once and only predicts the majority class is reported as broken, not scored."""
    import xgboost as xgb
    real = xgb.train

    def one_round(params, dtrain, num_boost_round, **kw):
        kw.pop("callbacks", None)
        b = real({**params, "eta": 0.0}, dtrain, 1, **kw)
        b.best_iteration = 0
        return b
    monkeypatch.setattr(xgb, "train", one_round)
    with pytest.raises(SystemExit, match="broken run"):
        baseline.main([_curated(tmp_path), str(tmp_path / "o"), "--tasks", "intent", "--rounds", "5", "--min-df", "1"])


def test_numeric_zero_is_not_missing_to_xgboost(tmp_path):
    """XGBoost treats unstored sparse entries as missing, so a real 0 must be stored and NaN left out."""
    import xgboost as xgb
    from mailrow.features import numeric_block
    num = pd.DataFrame({"a": [0.0, np.nan, 3.0], "b": [1.0, 2.0, 0.0], "c": [True, False, None]})
    m = numeric_block(num)
    assert xgb.DMatrix(m).num_nonmissing() == 7          # 9 cells, 2 missing; both zeros and False count
    df = baseline.load(_curated(tmp_path))
    f = Featurizer(min_df=1).fit(df)
    X = f.transform(df)
    j = f.names().index("links_count")
    col = X[:, j].toarray().ravel()
    assert (col == 0).sum() > 0 and X[:, j].nnz == len(df)  # every row stores links_count, zeros included


def test_class_missing_from_train_is_reported_unseen(tmp_path):
    """A source family only in testing (like the LLM-generated set) is left out of training, not a broken run."""
    cur = _curated(tmp_path)
    d = os.path.join(cur, "rows", "split=test_time", "part-0.parquet")
    t = pd.read_parquet(d)
    t.loc[t.index[:20], "prov_family"] = "llmgen"
    t.to_parquet(d, index=False)
    out = str(tmp_path / "o")
    assert baseline.main([cur, out, "--tasks", "source", "--rounds", "30", "--min-df", "1", "--threads", "2"]) == 0
    m = json.load(open(os.path.join(out, "source", "metrics.json")))
    assert m["unseen_in_train"] == ["llmgen"] and m["splits"]["test_time"]["unseen_rows"] == 20
    p = pd.read_parquet(os.path.join(out, "source", "preds.parquet"))
    assert (p.p_llmgen == 0).all() and np.allclose(p.filter(like="p_").sum(axis=1), 1, atol=1e-5)
    assert "Not in training, so not scored: llmgen (20 rows)" in open(os.path.join(out, "report.md")).read()


def _mixed(n=800, fams=("enron", "ceas08")):
    """Family independent of intent, with one word that only one family uses: the source tell blind mode must drop."""
    rng = np.random.default_rng(2)
    words = {"credential_phishing": "verify your account password now", "marketing": "big sale discount offer today",
             "personal_or_work": "lunch meeting tomorrow see you"}
    rows = []
    for i in range(n):
        intent, fam = list(words)[i % 3], fams[rng.integers(0, len(fams))]
        body = words[intent] + (" vincex hou ect" if fam == "enron" else " ") + f" sent {2000 + (fam == 'ceas08') * 8}"
        rows.append(dict(row_id=str(i), split="train" if i < 600 else "val", msg_subject="hi", msg_body=body,
                         who_from_freemail=bool(i % 2), present_links=fam == "enron", hist_prior_from_sender=1.0,
                         links_count=int(intent == "credential_phishing"), prov_family=fam, label_intent=intent,
                         label_bulk_p=0.1, cluster_families=[fam] if i % 50 else ["enron", "ceas08"]))
    return pd.DataFrame(rows)


def test_scrub_text_hides_dates_and_ids():
    from mailrow.features import scrub_text
    t = scrub_text("Sent 2008-03-12, ext 34567, see http://x.com/a or vince@enron.com ref 3f2a9b8c7d6e")
    assert not any(ch.isdigit() for ch in t) and "enron" not in t and "x.com" not in t
    assert "yearx" in t and "urlx" in t and "emailx" in t and "hexx" in t


def test_conditional_mi_is_zero_when_family_follows_intent():
    import scipy.sparse as sp
    from mailrow.features import conditional_mi
    intent = np.array(["a"] * 50 + ["b"] * 50)
    family = np.array(["x"] * 50 + ["y"] * 50)          # family is fixed by intent: nothing left to tell
    tell = np.r_[np.ones(50), np.zeros(50)]              # marks the intent (and so the family) perfectly
    rng = np.random.default_rng(0)
    fam2 = np.where(rng.random(100) < 0.5, "x", "y")      # family independent of intent
    X = sp.csr_matrix(np.c_[tell, fam2 == "x"])
    assert conditional_mi(X, family, intent)[0] < 1e-9
    cmi = conditional_mi(X, fam2, intent)
    assert cmi[1] > 0.9 and cmi[0] < 1e-9                 # the second column names the family within each intent


def test_blind_featurizer_drops_source_tells_keeps_intent_words():
    df = _mixed()
    tr = df[df.split == "train"]
    plain = Featurizer(min_df=1).fit(tr)
    blind = Featurizer(min_df=1, blind=True).fit(tr)
    assert "text:vincex" in plain.names() and "text:2008" in plain.names() and "present_links" in plain.names()
    names = blind.names()
    assert not any(n.startswith(("present_", "hist_")) for n in names)
    assert "text:vincex" not in names and "text:ect" not in names and not any(ch.isdigit() for n in names for ch in n)
    assert "text:vincex" in [d for d, _ in blind.dropped]
    assert {"text:password", "text:discount", "text:lunch", "links_count"} <= set(names)
    assert blind.transform(df).shape == (len(df), len(names))


def test_hold_out_moves_every_touching_cluster():
    df = _mixed()
    h = baseline.hold_out(df, ["ceas08"], log=lambda m: None)
    touched = df.cluster_families.map(lambda f: "ceas08" in f)
    assert set(h.split[touched]) == {"held_train", "held_val"}
    assert not h[h.split.isin(["train", "val"])].cluster_families.map(lambda f: "ceas08" in f).any()
    assert (h.split[~touched] == df.split[~touched]).all()
    with pytest.raises(SystemExit, match="not in the data"):
        baseline.hold_out(df, ["nosuch"], log=lambda m: None)


def test_baseline_holdout_blind_end_to_end(tmp_path):
    # Three corpora, so two are left to train on once CEAS-08 is held out and the enron-only words can be
    # seen to name a corpus. With one training corpus nothing separates sources and nothing is dropped.
    d = tmp_path / "c" / "rows"
    df = _mixed(1200, ("enron", "ceas08", "trec07"))
    df.loc[df.index[-60:], "split"] = "test_time"
    for s, g in df.groupby("split"):
        (d / f"split={s}").mkdir(parents=True)
        g.drop(columns="split").to_parquet(d / f"split={s}" / "part-0.parquet", index=False)
    out = str(tmp_path / "o")
    assert baseline.main([str(tmp_path / "c"), out, "--tasks", "intent,source", "--rounds", "60", "--min-df", "1",
                          "--threads", "2", "--holdout", "ceas08", "--blind"]) == 0
    m = json.load(open(os.path.join(out, "intent", "metrics.json")))
    assert m["holdout"] == ["ceas08"] and m["blind"] and m["dropped_for_blind"]
    assert "text:vincex" in [n for n, _ in m["dropped_for_blind"]]
    assert {"held_train", "held_val"} <= set(m["splits"]) and m["splits"]["held_train"]["accuracy"] > 0.95
    rep = open(os.path.join(out, "report.md")).read()
    assert "Held out by source: ceas08" in rep and "Source-blind inputs" in rep
