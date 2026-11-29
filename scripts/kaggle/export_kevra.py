"""Export the curated set as prompt pieces plus soft targets for Kevra stage 1 on Kaggle.

    PYTHONPATH=. python scripts/kaggle/export_kevra.py ~/data/curated ~/data/kaggle/sdm-kevra --gmail exclude|include

Each row becomes the pieces of one prompt (training-plan.md section 3), kept apart so the training script
can drop a group (feature dropout) and cut the body to a token budget:
  head     the sender (hashed) and the subject
  facts    the same facts Clef saw (mailrow.label.state_for: never authentication results, never the
           recipient's own actions on this message)
  history  the recipient's history with this sender, from the hist_ columns (mail before this one only),
           or "not available" for public mail, which has no recipient
  body     the message body
Targets:
  t_intent  Clef's probabilities over the ten intents, with "unclear" taken out and the rest renormalised.
            Rows labelled by rule (label_source rule_conversation) get all of it on personal_or_work.
  intent    the hard label (CLASSES order), for scoring
  bulk_p    Clef's bulk probability, bulk its 0/1 cut at 0.5
  interest  the recipient's interest in this sender (mailrow.decision.interest_labels): 0 wanted, 1 neutral,
            2 unwanted, -1 unknown. Always -1 on public mail. Stage 2's cost needs it.
Also families: the corpus families the row's near-duplicate cluster touches, comma-joined (dedup.py
cluster_families), so a held-out-by-source run can leave a whole family out without a near-copy leaking in.

The rule rows are labelled personal_or_work *because* the author wrote to the sender or replied
(mailrow.label GROUP), and the history line says whether the author wrote to the sender. So those rows are
easy by construction. label_source is exported so every score is also reported without them.

--gmail include puts the author's mail in the export: a private Kaggle dataset only, deleted with every
notebook version and output that read it once training is done (training-plan.md section 9).
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

from mailrow.baseline import CLASSES
from mailrow.decision import interest_labels
from mailrow.label import state_for

BODY_CHARS = 12000   # far past any token budget the trainer uses; the trainer cuts by tokens


def _num(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    return v


def history_text(r):
    """The recipient's history with this sender, as one line. Only mail before this one is counted."""
    if not bool(r.get("present_recipient")):
        return "not available"
    prior = _num(r.get("hist_prior_from_sender"))
    if prior is None:
        return "not available"
    prior, dom = int(prior), int(_num(r.get("hist_prior_from_domain")) or 0)
    wrote = "yes" if bool(r.get("hist_author_wrote_to_sender")) else "no"
    if prior == 0:
        return (f"first email from this sender; {dom} earlier from its domain; "
                f"recipient has written to this sender before: {wrote}")
    pct = lambda k: f"{round(100 * float(_num(r.get(k)) or 0))}%"   # noqa: E731
    return (f"{prior} earlier emails from this sender, {dom} from its domain; recipient read {pct('hist_prior_read_share')}, "
            f"replied to {pct('hist_prior_replied_share')}, {pct('hist_prior_spam_share')} sit in spam; "
            f"recipient has written to this sender before: {wrote}")


def targets(r):
    """Clef's intent probabilities over CLASSES, unclear removed and renormalised; rule rows one-hot."""
    if r.get("label_source") != "clef":
        t = np.zeros(len(CLASSES), dtype=np.float32)
        t[CLASSES.index(r["label_intent"])] = 1.0
        return t
    t = np.array([float(_num(r.get(f"label_p_{c}")) or 0.0) for c in CLASSES], dtype=np.float32)
    s = t.sum()
    if s <= 0:
        t[CLASSES.index(r["label_intent"])] = 1.0
        return t
    return t / s


def pieces(r):
    st = state_for(r)
    head = f"From: {st.get('from') or 'unknown'}\nSubject: {st.get('subject') or ''}\n"
    facts = json.dumps(st.get("facts", {}), separators=(",", ":"), ensure_ascii=False)
    return head, f"Facts: {facts}\n", f"Recipient history: {history_text(r)}\n", (r.get("msg_body") or "")[:BODY_CHARS]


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
    p = [pieces(r) for r in recs]
    out_df = pd.DataFrame({
        "row_id": df.row_id.to_numpy(), "split": df.split.to_numpy(), "is_gmail": df.is_gmail.to_numpy(),
        "label_source": df.label_source.astype(str).to_numpy(),
        "families": df.cluster_families.map(lambda f: ",".join(sorted(f)) if f is not None else "").to_numpy(),
        "head": [x[0] for x in p], "facts": [x[1] for x in p], "history": [x[2] for x in p], "body": [x[3] for x in p],
        "intent": df.label_intent.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(),
        "t_intent": [targets(r) for r in recs],
        "bulk_p": df.label_bulk_p.fillna(0).astype("float32").to_numpy(),
        "bulk": (df.label_bulk_p.fillna(0) >= 0.5).astype(int).to_numpy(),
        "interest": interest_labels(df)})
    if out_df.intent.isna().any():
        raise SystemExit(f"{int(out_df.intent.isna().sum())} rows with an intent outside CLASSES")
    for s, g in out_df.groupby("split"):
        g.to_parquet(os.path.join(out, f"{s}.parquet"), index=False)
    json.dump({"classes": CLASSES, "gmail": a.gmail, "rows": len(out_df)}, open(os.path.join(out, "meta.json"), "w"))
    for f in ("metrics.py", "decision.py"):
        shutil.copy(os.path.join(os.path.dirname(__file__), "..", "..", "mailrow", f), os.path.join(out, f))
    print(out_df.groupby(["split", "is_gmail"]).size().to_string())
    print(out_df.groupby(["split", "label_source"]).size().to_string())
    print(out_df[out_df.is_gmail].groupby(["split", "interest"]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
