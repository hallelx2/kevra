"""Write a pushable copy of the held-out XGBoost kernel, with the current mailrow package inside it.

    python scripts/kaggle/xgb_holdout/build.py ~/xgb_holdout_kernel [--runs source_blind,std_enron,...]
    kaggle kernels push -p ~/xgb_holdout_kernel

--runs keeps only the named runs, for the ones another machine hasn't done (a Kaggle script can't be given
environment variables, so the choice is written into the copy).
"""
import glob
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--runs", default="")
a = ap.parse_args()
out = os.path.expanduser(a.out)
os.makedirs(out, exist_ok=True)
code = {os.path.basename(p): open(p).read() for p in glob.glob(os.path.join(here, "..", "..", "..", "mailrow", "*.py"))}
src = open(os.path.join(here, "run_xgb_holdout.py")).read()
assert src.count("CODE = {}") == 1
src = src.replace("CODE = {}", f"CODE = {json.dumps(code)}", 1)
if a.runs:
    assert src.count('os.environ.get("XGB_RUNS", "")') == 1
    src = src.replace('os.environ.get("XGB_RUNS", "")', repr(a.runs), 1)
open(os.path.join(out, "run_xgb_holdout.py"), "w").write(src)
meta = json.load(open(os.path.join(here, "kernel-metadata.json")))
json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
print(f"{len(code)} mailrow files packed into {out}")
