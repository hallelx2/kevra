"""Held out by source for XGBoost, standard against source-blind inputs, with Kevra where it was run.

    PYTHONPATH=. python scripts/compare_xgb_holdout.py ~/data/baselines/kaggle_xgb/xgb/intent/intent \\
        ~/xgb_holdout_out ~/xgb_holdout_kaggle/xgb_holdout ~/kevra_full_out ~/kevra_holdout_out

For each held family F, the rows the published baseline scored in val after training on F (held_val) are
scored by four models on the same row_ids: XGBoost with F in training, XGBoost without F (standard
inputs), XGBoost without F (source-blind inputs), and for CEAS-08 Kevra with and without it. A bootstrap
interval is given on each model's drop. The source-blind source model and the blind intent model on the
usual splits are reported against the published baseline.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from mailrow import metrics as M
from mailrow.baseline import CLASSES

P = [f"p_{c}" for c in CLASSES]
HARM = [0, 1, 2, 3, 4]
BASE, VM, KG, KFULL, KHOLD = map(os.path.expanduser, sys.argv[1:6])


def run_dir(name):
    for root in (VM, KG):
        d = os.path.join(root, name)
        if os.path.exists(os.path.join(d, "report.md")):
            return d
    raise SystemExit(f"no finished run {name}")


def preds(d, task="intent"):
    return pd.read_parquet(os.path.join(d, task, "preds.parquet"))


def score(df):
    y, p = df.y.to_numpy(), df[P].to_numpy()
    pr = p.argmax(1)
    hm = np.isin(y, HARM)
    return {"n": len(y), "acc": (pr == y).mean(), "f1": M.macro_f1(y, pr, len(CLASSES)),
            "harm": np.isin(pr[hm], HARM).mean() if hm.any() else None, "nharm": int(hm.sum()), "ece": M.ece(y, p)}


def gap_ci(a, b):
    """Accuracy of a minus accuracy of b on the same rows, with a 2,000-draw bootstrap interval."""
    ra = a[P].to_numpy().argmax(1) == a.y.to_numpy()
    rb = b[P].to_numpy().argmax(1) == b.y.to_numpy()
    rng = np.random.default_rng(0)
    n = len(ra)
    d = [ra[i].mean() - rb[i].mean() for i in (rng.integers(0, n, n) for _ in range(2000))]
    return ra.mean() - rb.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def fmt(s):
    h = "–" if s["harm"] is None else f"{s['harm']:.1%} of {s['nharm']}"
    return f"{s['acc']:.1%} | {s['f1']:.3f} | {h} | {s['ece']:.3f}"


base = pd.read_parquet(os.path.join(BASE, "preds.parquet")).set_index("row_id")
out = {}
print("## Held-out rows from val, same row_ids for every model\n")
print("| family | model | accuracy | macro-F1 | harmful recall | ECE |\n|---|---|---|---|---|---|")
for fam in ("ceas08", "enron", "trec07"):
    std = preds(run_dir(f"std_{fam}")).set_index("row_id")
    bl = preds(run_dir(f"blind_{fam}")).set_index("row_id")
    hv = std[std.split == "held_val"].index
    full = base.loc[hv]
    rows = {"XGBoost, family in training": full, "XGBoost, held out": std.loc[hv], "XGBoost, held out, source-blind": bl.loc[hv]}
    if fam == "ceas08":
        kf = pd.read_parquet(os.path.join(KFULL, "preds_val.parquet")).set_index("row_id")
        kh = pd.read_parquet(os.path.join(KHOLD, "preds_held.parquet")).set_index("row_id")
        rows["Kevra, family in training"] = kf.loc[hv]
        rows["Kevra, held out"] = kh.loc[hv]
    for k, d in rows.items():
        assert (d.y.to_numpy() == full.y.to_numpy()).all(), (fam, k)
        print(f"| {fam} ({len(hv):,}) | {k} | {fmt(score(d))} |")
    g = {k: gap_ci(full, rows[k]) for k in ("XGBoost, held out", "XGBoost, held out, source-blind")}
    if fam == "ceas08":
        g["Kevra, held out"] = gap_ci(rows["Kevra, family in training"], rows["Kevra, held out"])
    out[fam] = g
print("\nDrop from holding the family out (accuracy with it in training minus without), 95% bootstrap interval:\n")
for fam, g in out.items():
    for k, (d, lo, hi) in g.items():
        print(f"- {fam}, {k}: {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")

print("\n## Held-out rows from train (no model saw them)\n")
print("| family | model | accuracy | macro-F1 | harmful recall | ECE |\n|---|---|---|---|---|---|")
for fam in ("ceas08", "enron", "trec07"):
    std = preds(run_dir(f"std_{fam}"))
    bl = preds(run_dir(f"blind_{fam}"))
    for k, d in (("standard", std), ("source-blind", bl)):
        h = d[d.split == "held_train"]
        print(f"| {fam} ({len(h):,}) | XGBoost held out, {k} | {fmt(score(h))} |")

print("\n## The other test splits\n")
print("| run | val | test_time | gold_cluster | gold |\n|---|---|---|---|---|")
acc = lambda d, s: (lambda x: f"{(x[P].to_numpy().argmax(1) == x.y.to_numpy()).mean():.1%}")(d[d.split == s])  # noqa: E731
b = base.reset_index()
print(f"| published baseline | {acc(b, 'val')} | {acc(b, 'test_time')} | {acc(b, 'gold_cluster')} | {acc(b, 'gold')} |")
for name in ("intent_blind", "std_ceas08", "blind_ceas08", "std_enron", "blind_enron", "std_trec07", "blind_trec07"):
    d = preds(run_dir(name))
    print(f"| {name} | {acc(d, 'val')} | {acc(d, 'test_time')} | {acc(d, 'gold_cluster')} | {acc(d, 'gold')} |")
for name in ("intent_blind", "blind_ceas08"):
    d = preds(run_dir(name))
    t = d[d.split == "test_time"]
    s = score(t)
    print(f"\n{name} test_time: macro-F1 {s['f1']:.3f}, harmful recall {s['harm']:.1%} of {s['nharm']}, ECE {s['ece']:.3f}")
s = score(b[b.split == "test_time"])
print(f"published baseline test_time: macro-F1 {s['f1']:.3f}, harmful recall {s['harm']:.1%} of {s['nharm']}, ECE {s['ece']:.3f}")

m = json.load(open(os.path.join(run_dir("source_blind"), "source", "metrics.json")))
v = m["splits"]["val"]
print(f"\n## Can the blind inputs still name the corpus?\n\nsource_blind on val: accuracy {v['accuracy']:.1%}, majority {v['majority']:.1%} "
      f"(standard inputs: 98.6%, majority 31.8%). {m['features']:,} features. Top: " + ", ".join(n for n, _ in m["top_features"][:15]))
