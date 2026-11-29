"""Score every model on the gold set against the final gold labels (Claude's, read by the author), and against Clef.

    PYTHONPATH=. python scripts/score_gold_final.py ~/gold_final.json name=path/to/preds.parquet ...

A preds file holds row_id and p_<intent> columns; rows outside the gold set are ignored.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from mailrow import metrics as M
from mailrow.baseline import CLASSES

P = [f"p_{c}" for c in CLASSES]
HARM = set(range(5))
gold = json.load(open(os.path.expanduser(sys.argv[1])))["labels"]
yg = {k: CLASSES.index(v["intent"]) for k, v in gold.items()}
print("| model | n | vs final gold | macro-F1 | harmful recall | ECE | vs Clef |\n|---|---|---|---|---|---|---|")
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    d = pd.read_parquet(os.path.expanduser(path))
    if "split" in d.columns:
        d = d[d.split == "gold"]
    d = d[d.row_id.isin(yg)]
    y = d.row_id.map(yg).to_numpy()
    p = d[P].to_numpy()
    pr = p.argmax(1)
    hm = np.isin(y, list(HARM))
    print(f"| {name} | {len(d)} | {(pr == y).mean():.1%} | {M.macro_f1(y, pr, len(CLASSES)):.3f} | "
          f"{np.isin(pr[hm], list(HARM)).mean():.0%} of {hm.sum()} | {M.ece(y, p):.3f} | {(pr == d.y.to_numpy()).mean():.1%} |")
clef_y = None
