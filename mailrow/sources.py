"""Readers for every corpus. Each yields work units; each unit yields (kind, payload, meta) items.

kind is 'raw' (RFC 822 bytes) or 'fields' (table columns). meta carries source, source_id, labels,
and any extra columns (Gmail's recipient labels).
"""
import base64
import glob
import gzip
import json
import mailbox
import os
import re
from datetime import datetime, timezone

from .context import Context  # noqa: F401  (type reference for readers of this module)

RAW = os.path.expanduser(os.environ.get("MAILROW_RAW", "~/data/raw"))
GMAIL = os.path.expanduser(os.environ.get("MAILROW_GMAIL", "~/data/gmail"))
# Each mailbox folder under GMAIL is named after its gws profile. Rows carry an alias instead, so account names stay
# off the rows: "default" is gmail_a, and MAILROW_GMAIL_ALIAS maps the others, e.g. "work=gmail_b,old=gmail_c".
GMAIL_ALIAS = {"default": "gmail_a", **dict(kv.split("=", 1) for kv in
                                           filter(None, os.environ.get("MAILROW_GMAIL_ALIAS", "").split(",")))}


# ---- units ------------------------------------------------------------------------------------
def units():
    """Every work unit, as (source_slug, reader_name, args). Small enough to run in parallel."""
    out = []
    sa = os.path.join(RAW, "spamassassin", "x")
    for folder in sorted(os.listdir(sa)) if os.path.isdir(sa) else []:
        files = sorted(f for f in os.listdir(os.path.join(sa, folder)) if f != "cmds")
        for i in range(0, len(files), 1000):
            out.append(("spamassassin", "spamassassin", (folder, files[i:i + 1000])))
    idx = os.path.join(RAW, "trec05", "trec05p-1", "full", "index")
    if os.path.exists(idx):
        lines = open(idx).read().split("\n")
        lines = [ln for ln in lines if ln.strip()]
        for i in range(0, len(lines), 4000):
            out.append(("trec05", "trec05", (lines[i:i + 4000],)))
    naz = os.path.join(RAW, "nazario")
    for f in sorted(os.listdir(naz)) if os.path.isdir(naz) else []:
        if f.startswith(("phishing", "private-phishing")) or f.endswith(".mbox"):
            out.append(("nazario", "nazario", (f,)))
    for f in sorted(glob.glob(os.path.join(RAW, "hf_seven", "*.parquet"))):
        import pyarrow.parquet as pq
        n = pq.ParquetFile(f).metadata.num_rows
        for i in range(0, n, 10_000):            # row ranges, so the 162k-row split doesn't run on one core
            out.append(("hf_seven", "hf_seven", (f, i, min(n, i + 10_000))))
    for f in sorted(glob.glob(os.path.join(RAW, "hf_aura", "*.csv"))):
        out.append(("aura", "aura", (f,)))
    for f in sorted(glob.glob(os.path.join(RAW, "hf_llmgen", "*.csv"))):
        out.append(("llmgen", "llmgen", (f,)))
    for acct in sorted(os.listdir(GMAIL)) if os.path.isdir(GMAIL) else []:
        for shard in sorted(glob.glob(os.path.join(GMAIL, acct, "messages-*.jsonl.gz"))):
            out.append((GMAIL_ALIAS.get(acct, "gmail_" + acct), "gmail", (acct, shard)))
    return out


def read(reader, args):
    return READERS[reader](*args)


# ---- raw corpora ------------------------------------------------------------------------------
def spamassassin(folder, files):
    family = "spam" if folder.startswith("spam") else "ham"
    for f in files:
        p = os.path.join(RAW, "spamassassin", "x", folder, f)
        with open(p, "rb") as fh:
            raw = fh.read()
        # the archives repeat messages across releases: the file name's hash part is the message id
        yield "raw", raw, {"source": "spamassassin", "source_id": f"{folder}/{f}", "label_original": folder,
                           "label_family": family}


def trec05(lines):
    base = os.path.join(RAW, "trec05", "trec05p-1", "full")
    for ln in lines:
        label, rel = ln.split()
        p = os.path.normpath(os.path.join(base, rel))
        with open(p, "rb") as fh:
            raw = fh.read()
        yield "raw", raw, {"source": "trec05", "source_id": rel.replace("../data/", ""), "label_original": label,
                           "label_family": "spam" if label == "spam" else "ham"}


def nazario(fname):
    p = os.path.join(RAW, "nazario", fname)
    box = mailbox.mbox(p, create=False)
    for key in box.iterkeys():
        try:
            raw = box.get_bytes(key)
        except Exception:
            continue
        head = raw[:600]
        if b"FOLDER INTERNAL DATA" in head and b"MAILER-DAEMON" in head:
            continue
        # mbox "From " separator line is not part of the message
        if raw.startswith(b"From "):
            raw = raw.split(b"\n", 1)[1] if b"\n" in raw else b""
        yield "raw", raw, {"source": "nazario", "source_id": f"{fname}#{key}", "label_original": "phishing",
                           "label_family": "phishing", "extra": {"prov_file": fname}}


# ---- table sources ----------------------------------------------------------------------------
def _s(v):
    """A table cell as text: empty for None / NaN / NA, whatever pandas made of a missing cell."""
    if v is None:
        return ""
    try:
        if v != v:   # NaN, pd.NA raises on comparison
            return ""
    except TypeError:
        return ""
    return str(v)


def _fam(label):
    return {0: "ham", 1: "spam_or_phishing"}.get(int(label), str(label))


def hf_seven(path, start=0, stop=None):
    import pyarrow.parquet as pq
    split = os.path.basename(path).split(".")[0]
    t = pq.read_table(path)
    stop = t.num_rows if stop is None else stop
    for i, r in enumerate(t.slice(start, stop - start).to_pylist(), start):
        yield "fields", dict(sender=_s(r.get("sender")), receiver=_s(r.get("receiver")), date=r.get("date"),
                             subject=_s(r.get("subject")), body=_s(r.get("text"))), {
            "source": f"hf_seven/{(r.get('dataset_name') or 'unknown').lower()}", "source_id": f"{split}:{i}",
            "label_original": str(r.get("label")), "label_family": _fam(r.get("label"))}


AURA_FAMILY = {"nigerian_fraud": "advance_fee", "nigerian_5": "advance_fee", "nazario": "phishing", "nazario_5": "phishing"}


def aura(path):
    import pandas as pd
    stem = os.path.basename(path).rsplit(".", 1)[0].lower()
    # the default C parser reads these files cleanly; the python engine split multi-line bodies into bogus rows
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for i, r in enumerate(df.to_dict("records")):
        r = {k: _s(v) for k, v in r.items()}
        lab = r.get("label", "").strip()
        fam = AURA_FAMILY.get(stem) if lab == "1" else ("ham" if lab == "0" else lab)
        yield "fields", dict(sender=r.get("sender", ""), receiver=r.get("receiver", ""), date=r.get("date") or None,
                             subject=r.get("subject", ""), body=r.get("body", "")), {
            "source": f"aura/{stem}", "source_id": str(i), "label_original": lab,
            "label_family": fam or ("spam_or_phishing" if lab == "1" else "ham")}


def llmgen(path):
    import pandas as pd
    stem = os.path.basename(path).rsplit(".", 1)[0].lower()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for i, r in enumerate(df.to_dict("records")):
        r = {k: _s(v) for k, v in r.items()}
        content = r.get("content", "")
        m = re.match(r"\s*subject\s*:\s*(.+?)\n(.*)", content, re.I | re.S)
        subject, body = (m.group(1).strip(), m.group(2)) if m else ("", content)
        lab = r.get("label", "")
        yield "fields", dict(subject=subject, body=body), {
            "source": f"llmgen/{stem}", "source_id": str(i), "label_original": lab,
            "label_family": "phishing" if lab == "1" else "ham", "extra": {"prov_synthetic": True}}


# ---- Gmail ------------------------------------------------------------------------------------
SYSTEM = {"INBOX", "SPAM", "TRASH", "UNREAD", "STARRED", "IMPORTANT", "SENT", "DRAFT", "CHAT"}


def gmail(acct, shard):
    alias = GMAIL_ALIAS.get(acct, "gmail_" + acct)
    with gzip.open(shard, "rt") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue   # a cut-off last line; the exporter refetches it on resume
            labels = rec.get("labelIds") or []
            raw = base64.urlsafe_b64decode(rec["raw"] + "=" * (-len(rec["raw"]) % 4))
            sent_at = datetime.fromtimestamp(int(rec["internalDate"]) / 1000, tz=timezone.utc) if rec.get("internalDate") else None
            cats = [x.replace("CATEGORY_", "").lower() for x in labels if x.startswith("CATEGORY_")]
            user = [x for x in labels if x.startswith("Label_")]
            extra = {
                "prov_thread_id": rec.get("threadId") or "",
                "rcpt_unread": "UNREAD" in labels,
                "rcpt_starred": "STARRED" in labels,
                "rcpt_important": "IMPORTANT" in labels,
                "rcpt_inbox": "INBOX" in labels,
                "rcpt_spam": "SPAM" in labels,
                "rcpt_trash": "TRASH" in labels,
                "rcpt_sent": "SENT" in labels,
                "rcpt_draft": "DRAFT" in labels,
                "rcpt_category": cats[0] if cats else "",
                "rcpt_user_labels": len(user),
                "present_recipient": True,
            }
            yield "raw", raw, {"source": alias, "source_id": rec["id"], "label_original": ",".join(sorted(set(labels) & SYSTEM)),
                               "label_family": "gmail_spam" if "SPAM" in labels else "", "sent_at": sent_at, "extra": extra}


READERS = {"spamassassin": spamassassin, "trec05": trec05, "nazario": nazario, "hf_seven": hf_seven, "aura": aura,
           "llmgen": llmgen, "gmail": gmail}
