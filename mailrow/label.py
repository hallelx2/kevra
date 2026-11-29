"""Label the kept rows with Clef on Cloudflare Workers AI.

    python -m mailrow.label run    ~/data/dataset ~/data/labels [--limit N] [--gmail none|clef|all] [--max-tokens N]
    python -m mailrow.label status ~/data/labels
    python -m mailrow.label finish ~/data/dataset ~/data/labels      # labels.parquet, review.parquet, report.md
    python -m mailrow.label curate ~/data/dataset ~/data/labels ~/data/curated   # the used rows, ready to train on

Each email is one independent call: Clef sees that email's state and the codebook questions, nothing
else, so the order rows are sent in never changes a label. Rows go out in a fixed order shuffled by a
hash of row_id, so a run that stops early has labelled a fair mix of every source.

The run can stop and resume at any point. Every answer is appended to raw/<session>.jsonl as it
arrives, and a rerun skips row ids already answered.

Gmail (training-plan.md 4.3) splits into three groups, decided by the author on 25 Nov 2026:
- clef:          received mail that isn't a conversation (bulk mail, one-off company mail, cold pitches,
                 anything harmful). Sent to Clef with --gmail clef.
- conversation:  received mail from someone the author has written to, mail the author replied to, or
                 mail Gmail files as personal. Never sent to Clef. finish labels it personal_or_work by
                 rule and flags a fixed sample of 200 for the author to check.
- sent:          mail the author wrote. Never sent to Clef. The author marks which are cold pitches.
--gmail all sends every Gmail row (not the plan, kept for completeness); the default, none, sends none.

The API token is read from CLOUDFLARE_API_TOKEN or, if unset, from --token-file, which is re-read
whenever a call comes back 401, so a short-lived OAuth token can be swapped in under a running job.
The token value is never printed or written anywhere else.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = os.path.join(HERE, "..", "scripts", "labeler", "questions.json")
ACCOUNT = os.environ.get("CF_ACCOUNT_ID", "")   # the Cloudflare account that runs Workers AI
MODEL = os.environ.get("CLEF_MODEL", "@cf/cloudflare/clef")
PRICE_PER_M = {"@cf/cloudflare/clef": 0.24, "@cf/cloudflare/clef-omni": 0.15, "@cf/cloudflare/clef-flash": 0.038}
BODY_CHARS = 8000
INTENTS = ["malware_delivery", "credential_phishing", "impersonation", "extortion", "advance_fee_fraud",
           "transactional", "marketing", "bulk_unsolicited", "cold_outreach", "personal_or_work", "unclear"]
HARMFUL = {"malware_delivery", "credential_phishing", "impersonation", "extortion", "advance_fee_fraud"}
REVIEW_BELOW = 0.6          # every unclear answer, and every answer whose top option is under 0.6 probability, goes to the author (25 Nov 2026)
MAX_ATTEMPTS = 6

COLUMNS = """row_id, split, prov_source, prov_label_family, msg_subject, msg_body,
    who_from_address, who_from_domain, who_from_freemail, who_display_brand_not_sender, who_display_brands,
    who_lookalike_brand, who_lookalike_kind, who_reply_to_differs, who_reply_to_freemail, who_undisclosed_recipients,
    att_present, att_extensions, att_real_types, att_executable, att_macro_capable, att_archive_encrypted,
    att_archive_holds_executable, att_double_extension, att_html, att_type_mismatch,
    links_present, links_count, links_domains, links_text_target_mismatch, links_shortened, links_lookalike_brands,
    links_ip_literal, form_html_forms, form_password_inputs, form_image_only, form_language,
    bulk_list_unsubscribe, bulk_esp, coalesce(present_recipient, false) present_recipient"""

GROUP = """case when not coalesce(present_recipient, false) then 'public'
    when coalesce(rcpt_sent, false) then 'sent'
    when coalesce(hist_author_wrote_to_sender, false) or coalesce(rcpt_replied, false) or rcpt_category = 'personal'
        then 'conversation'
    else 'clef' end"""
SCOPE = {"none": ("public",), "clef": ("public", "clef"), "all": ("public", "clef", "conversation", "sent")}
CONVERSATION_SAMPLE = 200


# ---- the state Clef sees ----------------------------------------------------------------------
def _val(v):
    """Parquet cells as plain JSON: lists from numpy arrays, None for NaN / empty."""
    if v is None:
        return None
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, (list, tuple)):
        v = [x for x in v if x not in (None, "")]
        return v or None
    if v == "" or v is False:
        return None
    return v


def state_for(r):
    """One email as Clef's state. Facts are included only when present, so table rows stay short.
    Held-back authentication results and the recipient's own actions are never included."""
    facts = {}

    def put(key, v):
        v = _val(v)
        if v is not None and v != 0:
            facts[key] = v

    put("sender_domain", r.get("who_from_domain"))
    put("sender_uses_free_mail", r.get("who_from_freemail"))
    if _val(r.get("who_display_brand_not_sender")):
        put("display_name_claims_brand_not_owned_by_sender", r.get("who_display_brands"))
    if _val(r.get("who_lookalike_brand")):
        facts["sender_domain_imitates_brand"] = f"{r['who_lookalike_brand']} ({r.get('who_lookalike_kind') or 'lookalike'})"
    put("reply_to_differs_from_sender", r.get("who_reply_to_differs"))
    put("reply_to_is_free_mail", r.get("who_reply_to_freemail"))
    put("recipients_hidden", r.get("who_undisclosed_recipients"))
    if _val(r.get("att_present")):
        att = {}
        for k, name in [("att_extensions", "extensions"), ("att_real_types", "real_types"), ("att_executable", "executable"),
                        ("att_macro_capable", "macro_capable"), ("att_archive_encrypted", "encrypted_archive"),
                        ("att_archive_holds_executable", "archive_holds_executable"),
                        ("att_double_extension", "double_extension"), ("att_html", "html_attachment"),
                        ("att_type_mismatch", "type_does_not_match_name")]:
            v = _val(r.get(k))
            if v not in (None, 0):
                att[name] = v
        facts["attachments"] = att or True
    if _val(r.get("links_present")):
        lk = {"count": int(r.get("links_count") or 0)}
        doms = _val(r.get("links_domains"))
        if doms:
            lk["domains"] = doms[:8]
        for k, name in [("links_text_target_mismatch", "shown_text_differs_from_target"), ("links_shortened", "shortened"),
                        ("links_lookalike_brands", "imitate_brands"), ("links_ip_literal", "raw_ip_address")]:
            v = _val(r.get(k))
            if v not in (None, 0):
                lk[name] = v
        facts["links"] = lk
    put("html_forms", r.get("form_html_forms"))
    put("password_fields", r.get("form_password_inputs"))
    put("image_only", r.get("form_image_only"))
    put("has_list_unsubscribe", r.get("bulk_list_unsubscribe"))
    put("sent_through_bulk_service", r.get("bulk_esp"))
    put("language", r.get("form_language"))
    body = r.get("msg_body") or ""
    st = {"from": r.get("who_from_address") or "", "subject": r.get("msg_subject") or "",
          "body": body[:BODY_CHARS] + (" [cut]" if len(body) > BODY_CHARS else "")}
    if facts:
        st["facts"] = facts
    return st


def order_key(row_id):
    return hashlib.sha256(f"label:{row_id}".encode()).digest()[:8]


# ---- token ------------------------------------------------------------------------------------
class Token:
    def __init__(self, path):
        self.path = os.path.expanduser(path) if path else None
        self.lock = threading.Lock()
        self.value = None
        self.read()

    def read(self):
        with self.lock:
            v = os.environ.get("CLOUDFLARE_API_TOKEN")
            if not v and self.path and os.path.exists(self.path):
                v = open(self.path).read().strip()
            if not v:
                raise SystemExit("no token: set CLOUDFLARE_API_TOKEN or pass --token-file")
            self.value = v
            return v


# ---- one call ---------------------------------------------------------------------------------
class Stop(Exception):
    pass


class Caller:
    def __init__(self, token, questions, endpoint=None, timeout=180):
        self.token, self.questions, self.timeout = token, questions, timeout
        if not endpoint and not ACCOUNT:
            raise SystemExit("set CF_ACCOUNT_ID to the Cloudflare account that runs Workers AI, or pass --endpoint")
        self.url = endpoint or f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/run/{MODEL}"
        self.recent = deque(maxlen=200)       # 1 ok / 0 failed, for the circuit breaker
        self.auth_fail_since = None
        self.stop = threading.Event()

    def _post(self, state):
        body = json.dumps({"state": state, "questions": self.questions}).encode()
        req = urllib.request.Request(self.url, data=body, headers={
            "Authorization": f"Bearer {self.token.value}", "Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=self.timeout))

    def label(self, row_id, state):
        last = ""
        for attempt in range(MAX_ATTEMPTS):
            if self.stop.is_set():
                raise Stop()
            t = time.time()
            try:
                res = self._post(state)
                res = res.get("result", res)
                self.recent.append(1)
                self.auth_fail_since = None
                return {"row_id": row_id, "ok": True, "answers": res["answers"],
                        "tokens": (res.get("usage") or {}).get("input_tokens"), "sec": round(time.time() - t, 3),
                        "attempts": attempt + 1}
            except urllib.error.HTTPError as e:
                msg = e.read()[:300].decode(errors="replace")
                last = f"{e.code} {msg}"
                if e.code == 401 or e.code == 403:
                    self.auth_fail_since = self.auth_fail_since or time.time()
                    if time.time() - self.auth_fail_since > 600:
                        self.stop.set()
                        raise Stop()
                    time.sleep(20)
                    self.token.read()
                    continue
                if e.code == 400 or e.code == 413:
                    if len(state.get("body", "")) > 2000 and ("token" in msg.lower() or "length" in msg.lower() or e.code == 413):
                        state = {**state, "body": state["body"][:len(state["body"]) // 2] + " [cut]"}
                        continue
                    self.recent.append(0)
                    return {"row_id": row_id, "ok": False, "error": last, "attempts": attempt + 1}
            except Exception as e:     # timeouts, resets, TLS, JSON
                last = f"{type(e).__name__} {str(e)[:200]}"
            self.recent.append(0)
            time.sleep(min(120, 2 ** attempt + random.random() * 2))
        return {"row_id": row_id, "ok": False, "error": last, "attempts": MAX_ATTEMPTS}

    def failing(self):
        return len(self.recent) >= 100 and sum(self.recent) / len(self.recent) < 0.5


# ---- run --------------------------------------------------------------------------------------
def done_ids(out):
    ok, tokens = set(), 0
    for f in sorted(os.listdir(os.path.join(out, "raw"))) if os.path.isdir(os.path.join(out, "raw")) else []:
        with open(os.path.join(out, "raw", f)) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue            # a line cut off by a kill; the row is simply redone
                if r.get("ok"):
                    ok.add(r["row_id"])
                    tokens += r.get("tokens") or 0
    return ok, tokens


def _view(con, dataset):
    con.execute(f"""create view k as select *, {GROUP} grp
                    from read_parquet('{dataset}/rows/*/*.parquet', hive_partitioning=true, union_by_name=true)""")


def load_rows(dataset, gmail):
    con = duckdb.connect()
    _view(con, dataset)
    groups = ",".join(f"'{g}'" for g in SCOPE[gmail])
    return con.execute(f"select {COLUMNS} from k where grp in ({groups})").df()


def run(a):
    dataset, out = os.path.expanduser(a.dataset), os.path.expanduser(a.out)
    os.makedirs(os.path.join(out, "raw"), exist_ok=True)
    # one run per output folder: two would label the same rows in the same order and pay twice
    import fcntl
    lock = open(os.path.join(out, "run.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another labelling run is already writing to {out}")
    questions = json.load(open(a.questions))
    qhash = hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest()[:12]
    meta_p = os.path.join(out, "run.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    if meta and meta.get("questions_sha") != qhash and not a.allow_new_questions:
        raise SystemExit(f"questions changed since this run started ({meta['questions_sha']} -> {qhash}); "
                         "use a new --out or pass --allow-new-questions")
    meta.update({"model": MODEL, "questions_sha": qhash, "body_chars": BODY_CHARS, "gmail": a.gmail})
    json.dump(meta, open(meta_p, "w"), indent=1)

    done, spent = done_ids(out)
    df = load_rows(dataset, a.gmail)
    df = df[~df.row_id.isin(done)]
    df = df.assign(_k=df.row_id.map(order_key)).sort_values("_k").drop(columns="_k")
    if a.limit:
        df = df.head(a.limit)
    todo = df.to_dict("records")
    print(f"{len(done):,} already labelled ({spent:,} tokens). {len(todo):,} to do. model {MODEL}, questions {qhash}", flush=True)
    if not todo:
        return 0

    caller = Caller(Token(a.token_file), questions, endpoint=a.endpoint)
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    raw = open(os.path.join(out, "raw", f"{session}.jsonl"), "a")
    wlock = threading.Lock()
    n_ok = n_bad = 0
    tok = spent
    t0 = time.time()
    last_print = 0

    def work(r):
        return caller.label(r["row_id"], state_for(r))

    it = iter(todo)
    with ThreadPoolExecutor(a.concurrency) as ex:
        pending = set()
        for _ in range(a.concurrency * 2):
            r = next(it, None)
            if r is None:
                break
            pending.add(ex.submit(work, r))
        while pending:
            fut = next(as_completed(pending))
            pending.discard(fut)
            try:
                res = fut.result()
            except Stop:
                continue
            res.update({"model": MODEL, "questions_sha": qhash, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            with wlock:
                raw.write(json.dumps(res) + "\n")
                raw.flush()
            if res["ok"]:
                n_ok += 1
                tok += res.get("tokens") or 0
            else:
                n_bad += 1
            stop_reason = None
            if caller.stop.is_set():
                stop_reason = "authentication kept failing for 10 minutes"
            elif a.max_tokens and tok >= a.max_tokens:
                stop_reason = f"token budget {a.max_tokens:,} reached"
            elif caller.failing():
                stop_reason = "more than half of the last 200 calls failed"
            if stop_reason:
                caller.stop.set()
                print(f"stopping: {stop_reason}", flush=True)
                for p in pending:
                    p.cancel()
                break
            r = next(it, None)
            if r is not None:
                pending.add(ex.submit(work, r))
            if time.time() - last_print > a.every:
                last_print = time.time()
                el = time.time() - t0
                rate = (n_ok + n_bad) / el
                left = (len(todo) - n_ok - n_bad) / rate / 3600 if rate else 0
                print(f"{n_ok + n_bad:,}/{len(todo):,} ({n_bad} failed), {rate:.1f}/s, {tok / 1e6:.1f}M tokens "
                      f"(${tok / 1e6 * PRICE_PER_M.get(MODEL, 0):.2f}), about {left:.1f} h left", flush=True)
    raw.close()
    print(f"done: {n_ok:,} labelled, {n_bad:,} failed, {tok:,} tokens in total "
          f"(${tok / 1e6 * PRICE_PER_M.get(MODEL, 0):.2f}), {time.time() - t0:.0f} s", flush=True)
    return 1 if caller.stop.is_set() and not (a.max_tokens and tok >= a.max_tokens) else 0


# ---- finish -----------------------------------------------------------------------------------
def flatten(out):
    """Last good answer per row (a row redone after a cut-off line keeps its newest answer)."""
    rows = {}
    errors = {}
    for f in sorted(os.listdir(os.path.join(out, "raw"))):
        with open(os.path.join(out, "raw", f)) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get("ok"):
                    errors[r["row_id"]] = r.get("error", "")
                    continue
                errors.pop(r["row_id"], None)
                it = r["answers"]["intent"]
                probs = it.get("probabilities") or {}
                top = it.get("choice") or max(probs, key=probs.get)
                rec = {"row_id": r["row_id"], "intent": top, "intent_confidence": it.get("confidence"),
                       "intent_top_p": probs.get(top), "bulk_p": r["answers"]["bulk"].get("noul"),
                       "tokens": r.get("tokens"), "model": r.get("model"), "questions_sha": r.get("questions_sha"),
                       "labelled_at": r.get("at")}
                for k in INTENTS:
                    rec[f"p_{k}"] = probs.get(k)
                rows[r["row_id"]] = rec
    return list(rows.values()), errors


def finish(a):
    import pandas as pd
    dataset, out = os.path.expanduser(a.dataset), os.path.expanduser(a.out)
    rows, errors = flatten(out)
    lab = pd.DataFrame(rows)
    con = duckdb.connect()
    con.register("lab", lab)
    _view(con, dataset)
    harmful = ",".join(f"'{h}'" for h in HARMFUL)
    sent_groups = SCOPE[a.gmail]
    clef_part = f"""
        select k.split, k.prov_source source, k.prov_label_family label_family, k.grp, 'clef' label_source, lab.*,
          lab.intent = 'unclear' or lab.intent_top_p < {REVIEW_BELOW} needs_review,
          (k.prov_label_family in ('phishing','advance_fee') and lab.intent not in ({harmful}) and lab.intent <> 'unclear')
            or (k.prov_label_family = 'ham' and lab.intent in ({harmful})) source_disagrees
        from lab join k using (row_id)"""
    # Gmail the plan keeps away from Clef: conversations by rule (a fixed sample flagged for the author),
    # sent mail left to the author. Rows Clef did answer (with --gmail all) keep Clef's answer.
    rule_part = f"""
        select k.split, k.prov_source source, k.prov_label_family label_family, k.grp,
          case k.grp when 'conversation' then 'rule_conversation' else 'author' end label_source,
          k.row_id, case k.grp when 'conversation' then 'personal_or_work' end intent,
          null::double intent_confidence, null::double intent_top_p, null::double bulk_p, null::bigint tokens,
          null::varchar model, null::varchar questions_sha, null::varchar labelled_at,
          {", ".join("null::double p_" + i for i in INTENTS)},
          k.grp = 'sent' or row_number() over (partition by k.grp order by sha256('review:' || k.row_id::varchar))
            <= {CONVERSATION_SAMPLE} needs_review,
          false source_disagrees
        from k anti join lab using (row_id) where k.grp in ('conversation', 'sent')"""
    full = con.execute(clef_part + (" union all by name " + rule_part if a.gmail == "clef" else "")).df()
    full = full[full.grp.isin(sent_groups + (("conversation", "sent") if a.gmail == "clef" else ()))]
    # The author doesn't review the queue (decided 25 Nov 2026). A row is used, for training and for
    # testing alike, only when it has an intent the author didn't have to check: a confident Clef answer
    # (not unclear, top option at least REVIEW_BELOW) or the conversation rule. Sent mail has no intent.
    full["drop_reason"] = None
    full.loc[(full.label_source == "clef") & full.needs_review, "drop_reason"] = "clef_unsure"
    full.loc[full.intent.isna(), "drop_reason"] = "no_intent"
    full["use"] = full.drop_reason.isna()
    full.to_parquet(os.path.join(out, "labels.parquet"), index=False)
    full[full.needs_review | full.source_disagrees].to_parquet(os.path.join(out, "review.parquet"), index=False)
    con.register("f", full)
    q = lambda s: con.execute(s)  # noqa: E731
    groups = ",".join(f"'{g}'" for g in SCOPE[a.gmail])
    todo, = con.execute(f"select count(*) from k where grp in ({groups})").fetchone()
    tok = int(full.tokens.fillna(0).sum())
    md = ["# Clef labelling report\n",
          f"Clef labelled {int((full.label_source == 'clef').sum()):,} of the {todo:,} rows sent to it ({len(errors):,} failed after retries). Model {full.model.iloc[0] if len(full) else MODEL}. "
          f"{tok:,} input tokens, about ${tok / 1e6 * PRICE_PER_M.get(MODEL, 0):.2f}.\n",
          f"Sent to the author: {int(full.needs_review.sum()):,} rows ({full.needs_review.mean():.1%}): Clef answers that are unclear "
          f"or whose top option is under {REVIEW_BELOW} probability, the conversation sample, and the author's sent mail. Separately, {int(full.source_disagrees.sum()):,} where Clef and the source label disagree on harm.\n",
          "\n## What is used\n", _md(q("select coalesce(drop_reason, 'used') status, count(*) n from f group by 1 order by 2 desc")),
          "\n## Used rows by intent\n", _md(q("select intent, count(*) filter (where use) used, count(*) labelled, "
                                              "round(avg(use::int),3) share_used from f where intent is not null group by 1 order by 2 desc")),
          "\n## Used rows by split\n", _md(q("select split, count(*) filter (where use) used, count(*) labelled from f group by 1 order by 1")),
          "\n## Where each label comes from\n", _md(q("select grp \"group\", label_source, count(*) n, "
                                                   "sum(needs_review::int) to_author from f group by 1, 2 order by 1, 2")),
          "\n## Intents (Clef)\n", _md(q("select intent, count(*) n, round(avg(intent_confidence),3) mean_conf, "
                                 "round(avg(needs_review::int),3) review_share from f where label_source = 'clef' group by 1 order by 2 desc")),
          "\n## Intent by source label\n", _md(q("pivot (select label_family, intent from f where label_source = 'clef') on intent using count(*) group by label_family order by label_family")),
          "\n## By split\n", _md(q("select split, count(*) n, round(avg(needs_review::int),3) review_share from f group by 1 order by 1")),
          "\n## Bulk\n", _md(q("select intent, round(avg(bulk_p),3) mean_bulk_p from f group by 1 order by 2 desc"))]
    if errors:
        from collections import Counter
        md += ["\n## Failures\n", "\n".join(f"- {n} x {e[:120]}" for e, n in Counter(errors.values()).most_common(10))]
    text = "\n".join(md) + "\n"
    open(os.path.join(out, "report.md"), "w").write(text)
    print(text)
    return 0


SMALL_CLASS = 50     # fewer used train rows than this and an intent is reported as too small to learn


def curate(a):
    """Write the rows training and testing use: every dataset column plus its label, one folder per split.

    Only rows marked use=true in labels.parquet go in. Label columns are prefixed label_ so they can't be
    mistaken for inputs. manifest.md counts each intent in each split and names the intents too small to
    learn, which the write-up reports as limitations.
    """
    dataset, labels, out = (os.path.expanduser(x) for x in (a.dataset, a.labels, a.out))
    lab_path = os.path.join(labels, "labels.parquet")
    if not os.path.exists(lab_path):
        raise SystemExit(f"{lab_path} missing: run finish first")
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty: remove it to curate again")
    os.makedirs(out)
    con = duckdb.connect()
    con.execute(f"""create view k as select * from read_parquet('{dataset}/rows/*/*.parquet', hive_partitioning=true, union_by_name=true)""")
    probs = ", ".join(f"l.p_{i} label_p_{i}" for i in INTENTS)
    con.execute(f"""create table c as
        select k.*, l.intent label_intent, l.intent_top_p label_intent_top_p, {probs}, l.bulk_p label_bulk_p,
               l.label_source label_source
        from k join read_parquet('{lab_path}') l using (row_id) where l.use""")
    con.execute(f"copy c to '{out}/rows' (format parquet, partition_by (split), compression zstd)")
    n, = con.execute("select count(*) from c").fetchone()
    splits = [r[0] for r in con.execute("select distinct split from c order by 1").fetchall()]
    cols = ", ".join(f"count(*) filter (where split = '{s}') \"{s}\"" for s in splits)
    # duckdb's execute returns the connection, so each table is rendered before the next query runs
    pivot = _md(con.execute(f"select label_intent intent, {cols}, count(*) total from c group by 1 order by total desc"))
    by_source = _md(con.execute("select label_source, split, count(*) n from c group by 1, 2 order by 1, 2"))
    small = con.execute(f"""select label_intent, count(*) from c where split = 'train' group by 1
                            having count(*) < {SMALL_CLASS} order by 2""").fetchall()
    absent = sorted(set(INTENTS) - {"unclear"} - {r[0] for r in con.execute("select distinct label_intent from c where split = 'train'").fetchall()})
    md = ["# Curated dataset\n",
          f"{n:,} rows: the rows in `{lab_path}` marked use=true, joined to every dataset column. "
          "Label columns start with `label_`. Rows Clef was unsure of and sent mail with no intent are left out.\n",
          "\n## Rows per intent and split\n", pivot,
          "\n## By label source\n", by_source,
          f"\n## Too small to learn (under {SMALL_CLASS} train rows)\n",
          "\n".join(f"- {i}: {c:,}" for i, c in small) or "None.",
          "\n".join(f"- {i}: none" for i in absent)]
    text = "\n".join(md) + "\n"
    open(os.path.join(out, "manifest.md"), "w").write(text)
    print(text)
    return 0


def _md(cur):
    cols = [d[0] for d in cur.description]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in cur.fetchall():
        lines.append("| " + " | ".join("" if v is None else (f"{v:,}" if isinstance(v, int) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def status(a):
    out = os.path.expanduser(a.out)
    ok, tok = done_ids(out)
    print(f"{len(ok):,} labelled, {tok:,} tokens (${tok / 1e6 * PRICE_PER_M.get(MODEL, 0):.2f})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("dataset")
    r.add_argument("out")
    r.add_argument("--limit", type=int)
    r.add_argument("--gmail", choices=list(SCOPE), default="none")
    r.add_argument("--concurrency", type=int, default=16)
    r.add_argument("--max-tokens", type=int, default=0)
    r.add_argument("--token-file", default="~/.cf/clef_token")
    r.add_argument("--endpoint")
    r.add_argument("--questions", default=QUESTIONS)
    r.add_argument("--allow-new-questions", action="store_true")
    r.add_argument("--every", type=float, default=60)
    s = sub.add_parser("status")
    s.add_argument("out")
    f = sub.add_parser("finish")
    f.add_argument("dataset")
    f.add_argument("out")
    f.add_argument("--gmail", choices=list(SCOPE), default="none")
    c = sub.add_parser("curate")
    c.add_argument("dataset")
    c.add_argument("labels")
    c.add_argument("out")
    a = ap.parse_args(argv)
    return {"run": run, "status": status, "finish": finish, "curate": curate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
