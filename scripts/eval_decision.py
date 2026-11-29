"""Score intent-only models on the routing decision, with the draft cost table (mailrow/decision.py).

    PYTHONPATH=. python scripts/eval_decision.py ~/data/kaggle/sdm-kevra-s2 out.json \
        kevra1=~/kevra_full_out xgb=~/data/baselines/kaggle_xgb/xgb/intent/intent/preds.parquet enc=~/data/baselines/kaggle_enc

A model is a directory of preds_<split>.parquet files or one parquet with a split column, with row_id and p_<intent>
columns. These models have no interest answer, so their decision is the policy in code with the interest prior
(decision.expected_cost_prior), the prior taken from the export's training rows. Next to them: the cheapest
action given the labels (oracle) and inbox for everything. Stage 2's own report scores its model on the same
rows with the same functions, so the numbers line up.

Only rows present in a model's predictions are scored for it; the row counts are in the output.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from mailrow import decision as D


def load_preds(path):
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        parts = []
        for p in sorted(glob.glob(os.path.join(path, "preds_*.parquet"))):
            parts.append(pd.read_parquet(p).assign(split=os.path.basename(p)[6:-8]))
        return pd.concat(parts, ignore_index=True)
    return pd.read_parquet(path)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    data, out, models = os.path.expanduser(argv[0]), argv[1], dict(a.split("=", 1) for a in argv[2:])
    train = pd.read_parquet(os.path.join(data, "train.parquet"), columns=["t_intent", "interest"])
    prior = D.interest_prior(np.stack(train.t_intent.to_numpy()), train.interest.to_numpy())
    pcols = [f"p_{c}" for c in D.CLASSES]
    res = {"prior": prior.tolist(), "splits": {}}
    lines = ["| split | model | rows | mean cost | regret | mean cost, all | harmful in inbox | wanted blocked | wanted not in inbox |",
             "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v, pct=False: "–" if v is None else (f"{v:.1%}" if pct else f"{v:.3f}")   # noqa: E731
    preds = {m: load_preds(p) for m, p in models.items()}
    for split in ("val", "test_time", "gold_cluster", "gold"):
        f = os.path.join(data, f"{split}.parquet")
        if not os.path.exists(f):
            continue
        d = pd.read_parquet(f, columns=["row_id", "t_intent", "interest", "is_gmail"])
        T, q = np.stack(d.t_intent.to_numpy()).astype(np.float64), d.interest.to_numpy()
        oc, _ = D.cost_vectors(T, q, prior)
        res["splits"][split] = {}
        rows = {"oracle": D.decision_report(T, q, np.nan_to_num(oc, nan=np.inf).argmin(1), prior),
                "inbox": D.decision_report(T, q, np.zeros(len(d), dtype=np.int64), prior)}
        for m, p in preds.items():
            p = p[p.split == split] if "split" in p.columns else p
            j = d.merge(p[["row_id"] + pcols], on="row_id", how="inner")
            if not len(j):
                continue
            Tj, qj = np.stack(j.t_intent.to_numpy()).astype(np.float64), j.interest.to_numpy()
            acts = D.expected_cost_prior(j[pcols].to_numpy(), prior).argmin(1)
            rows[m] = D.decision_report(Tj, qj, acts, prior)
            g = j.is_gmail.to_numpy()
            if g.any() and (~g).any():
                rows[f"{m}:gmail"] = D.decision_report(Tj[g], qj[g], acts[g], prior)
        res["splits"][split] = rows
        for m, r in rows.items():
            lines.append(f"| {split} | {m} | {r['n']:,} | {fmt(r['mean_cost'])} | {fmt(r['regret'])} | {fmt(r.get('mean_cost_all'))} | "
                         f"{fmt(r['harmful_in_inbox'], 1)} | {fmt(r['wanted_blocked'], 1)} | {fmt(r['wanted_not_inbox'], 1)} |")
    json.dump(res, open(out, "w"), indent=1)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
