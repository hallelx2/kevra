"""Export the curated set as text plus labels for the encoder baseline on Kaggle.

    PYTHONPATH=. python scripts/kaggle/export_encoder.py ~/data/curated ~/data/kaggle/encoder --gmail exclude|include

Each row becomes one text: the subject, the same facts Clef saw (mailrow.label.state_for, which never
includes authentication results or the recipient's own actions), then the body. Addresses and non-public
domains are already hashed in the curated rows. Labels are the intent index (CLASSES order) and bulk 0/1.

--gmail include puts the author's mail in the export. training-plan.md section 9 sets the rules for that:
a private Kaggle dataset only, deleted with every notebook version and output that read it once
training is done.
"""
import argparse
import json
import os
import shutil
import sys

import pandas as pd

from mailrow.baseline import CLASSES
from mailrow.label import state_for

BODY_CHARS = 3000


def text_for(r):
    st = state_for(r)
    facts = json.dumps(st.get("facts", {}), separators=(",", ":"), ensure_ascii=False)
    return f"Subject: {st.get('subject', '')}\nFacts: {facts}\n\n{(r.get('msg_body') or '')[:BODY_CHARS]}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("curated")
    ap.add_argument("out")
    ap.add_argument("--gmail", choices=("exclude", "include"), required=True)
    a = ap.parse_args(argv)
    out = os.path.expanduser(a.out)
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty")
    os.makedirs(out, exist_ok=True)
    df = pd.read_parquet(os.path.join(os.path.expanduser(a.curated), "rows"))
    df["split"] = df["split"].astype(str)
    df["is_gmail"] = df.prov_source.str.startswith("gmail")
    if a.gmail == "exclude":
        df = df[~df.is_gmail]
    recs = df.to_dict("records")
    out_df = pd.DataFrame({
        "row_id": df.row_id.to_numpy(), "split": df.split.to_numpy(), "is_gmail": df.is_gmail.to_numpy(),
        "text": [text_for(r) for r in recs],
        "intent": df.label_intent.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(),
        "bulk": (df.label_bulk_p.fillna(0) >= 0.5).astype(int).to_numpy()})
    for s, g in out_df.groupby("split"):
        g.to_parquet(os.path.join(out, f"{s}.parquet"), index=False)
    json.dump({"classes": CLASSES, "gmail": a.gmail, "rows": len(out_df)}, open(os.path.join(out, "meta.json"), "w"))
    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "..", "mailrow", "metrics.py"), os.path.join(out, "metrics.py"))
    print(out_df.groupby(["split", "is_gmail"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
