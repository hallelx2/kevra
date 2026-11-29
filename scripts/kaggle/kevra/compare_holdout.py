"""Compare a held-out-by-source Kevra run with the full run, row for row.

    PYTHONPATH=. python scripts/kaggle/kevra/compare_holdout.py ~/kevra_full_out ~/kevra_holdout_out

The full run scored every val row, including the held family's, after training on that family. The
held-out run scored the same rows (in preds_held) without having seen it. Both runs' val, test_time,
gold and gold_cluster predictions are compared on shared row_ids, with a bootstrap interval on the
accuracy gap.
"""
import os, sys, numpy as np, pandas as pd
from mailrow import metrics as M
from mailrow.baseline import CLASSES
P = [f"p_{c}" for c in CLASSES]
FULL, HOLD = map(os.path.expanduser, sys.argv[1:3])
full_v = pd.read_parquet(f"{FULL}/preds_val.parquet").set_index("row_id")
hold = pd.read_parquet(f"{HOLD}/preds_held.parquet").set_index("row_id")
hold_v = pd.read_parquet(f"{HOLD}/preds_val.parquet").set_index("row_id")
k = len(CLASSES)
def show(name, ids, a, b):
    A, B = a.loc[ids], b.loc[ids]
    assert (A.y.values == B.y.values).all()
    y = A.y.values
    pa, pb = A[P].values, B[P].values
    ra, rb = pa.argmax(1) == y, pb.argmax(1) == y
    rng = np.random.default_rng(0); n = len(y)
    d = [ (ra[i].mean() - rb[i].mean()) for i in (rng.integers(0, n, n) for _ in range(2000))]
    print(f"\n== {name}: {n} rows")
    print(f"accuracy  with-in-training {ra.mean():.4f}  held-out {rb.mean():.4f}  diff {ra.mean()-rb.mean():+.4f}  95% CI [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]")
    print(f"discordant: right only with source in training {int((ra&~rb).sum())}, right only held out {int((~ra&rb).sum())}")
    print(f"macro-F1  {M.macro_f1(y, pa.argmax(1), k):.3f}  {M.macro_f1(y, pb.argmax(1), k):.3f}")
    print(f"ECE       {M.ece(y, pa):.4f}  {M.ece(y, pb):.4f}   NLL {M.nll(y, pa):.4f}  {M.nll(y, pb):.4f}")
    harm = [0,1,2,3,4]
    hm = np.isin(y, harm)
    if hm.any():
        print(f"harmful recall (any harmful class) {np.isin(pa.argmax(1)[hm], harm).mean():.3f}  {np.isin(pb.argmax(1)[hm], harm).mean():.3f}  (n={hm.sum()})")
    ca, cb = M.per_class(y, pa.argmax(1), k), M.per_class(y, pb.argmax(1), k)
    for c in range(k):
        if ca[c]["support"]:
            f = lambda r: "-" if r is None else f"{r:.3f}"
            print(f"  {CLASSES[c]:22s} n={ca[c]['support']:5d}  recall {f(ca[c]['recall'])} -> {f(cb[c]['recall'])}   precision {f(ca[c]['precision'])} -> {f(cb[c]['precision'])}")
    # where the held-out model's errors went
    wrong = ~rb
    if wrong.any():
        t = pd.crosstab(pd.Series(np.array(CLASSES)[y[wrong]], name="true"), pd.Series(np.array(CLASSES)[pb.argmax(1)[wrong]], name="held-out pred"))
        print(t.to_string())
ids = full_v.index.intersection(hold.index)
show("CEAS-08 val rows (full run had CEAS-08 in training; held-out run did not)", ids, full_v, hold)
ids2 = full_v.index.intersection(hold_v.index)
show("the other val rows (both runs trained alike on these sources)", ids2, full_v, hold_v)
for s in ("test_time", "gold", "gold_cluster"):
    a = pd.read_parquet(f"{FULL}/preds_{s}.parquet").set_index("row_id")
    b = pd.read_parquet(f"{HOLD}/preds_{s}.parquet").set_index("row_id")
    i = a.index.intersection(b.index)
    ya = a.loc[i]; yb = b.loc[i]
    print(f"\n{s}: {len(i)} shared of {len(a)}/{len(b)}; accuracy full {(ya[P].values.argmax(1)==ya.y.values).mean():.4f} held-out run {(yb[P].values.argmax(1)==yb.y.values).mean():.4f}")
