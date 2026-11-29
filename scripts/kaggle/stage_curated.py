"""Stage the curated rows and the mailrow code as one flat folder for a private Kaggle dataset.

    PYTHONPATH=. python scripts/kaggle/stage_curated.py ~/data/curated ~/data/kaggle/sdm-curated

Kaggle datasets are flat files, so each split is one parquet (curated_<split>.parquet) and the mailrow
package travels as mailrow_src.json (file name to source), which the notebook writes back out.
"""
import glob
import json
import os
import sys

import pandas as pd


def main(src, out):
    src, out = os.path.expanduser(src), os.path.expanduser(out)
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty")
    os.makedirs(out, exist_ok=True)
    for d in sorted(glob.glob(os.path.join(src, "rows", "split=*"))):
        s = d.split("split=")[1]
        df = pd.read_parquet(d)
        df.to_parquet(os.path.join(out, f"curated_{s}.parquet"), index=False, compression="zstd")
        print(s, len(df))
    here = os.path.join(os.path.dirname(__file__), "..", "..", "mailrow")
    code = {os.path.basename(p): open(p).read() for p in glob.glob(os.path.join(here, "*.py"))}
    json.dump(code, open(os.path.join(out, "mailrow_src.json"), "w"))
    print(f"{len(code)} code files")


if __name__ == "__main__":
    main(*sys.argv[1:3])
