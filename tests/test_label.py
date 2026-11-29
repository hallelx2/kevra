"""The labelling run against a fake Clef: retries, resume, budget stop, Gmail exclusion, the report."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from mailrow import label

INTENTS = label.INTENTS


def _answer(intent, conf):
    top = 0.9 if conf >= 0.6 else 0.35          # a vague answer has a low top probability too
    probs = {k: (top if k == intent else 0.01) for k in INTENTS}
    return {"result": {"answers": {"intent": {"type": "choice", "choice": intent, "probabilities": probs, "confidence": conf},
                                   "bulk": {"type": "noul", "noul": 0.2}}, "usage": {"input_tokens": 100}}}


class Fake:
    def __init__(self):
        self.calls = []
        self.fail_first = {}         # row marker -> remaining failures (status code)
        self.lock = threading.Lock()

    def serve(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                st = body["state"]
                with fake.lock:
                    fake.calls.append(st)
                    marker = st["subject"]
                    codes = fake.fail_first.get(marker)
                    code = codes.pop(0) if codes else 200
                assert self.headers["Authorization"] == "Bearer test-token"
                if code != 200:
                    self.send_response(code)
                    self.end_headers()
                    self.wfile.write(b'{"errors":["busy"]}')
                    return
                intent = "credential_phishing" if "verify" in st["body"] else "personal_or_work"
                conf = 0.3 if "vague" in st["body"] else 0.9
                out = json.dumps(_answer(intent, conf)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_port}/run"


def _dataset(tmp_path):
    rows = []
    for i in range(30):
        rows.append(dict(row_id=i, split="train", prov_source="nazario" if i < 10 else "spamassassin",
                         prov_label_family="phishing" if i < 10 else "ham",
                         msg_subject=f"s{i}", msg_body=("please verify your account" if i < 8 else "lunch at noon? vague" if i == 12 else "see you at lunch"),
                         who_from_address=f"u_{i}@example.com", who_from_domain="example.com", who_from_freemail=False,
                         who_display_brand_not_sender=i == 1, who_display_brands=["paypal"] if i == 1 else [],
                         who_lookalike_brand="paypal" if i == 2 else None, who_lookalike_kind="typo" if i == 2 else None,
                         who_reply_to_differs=False, who_reply_to_freemail=False, who_undisclosed_recipients=False,
                         att_present=i == 3, att_extensions=["exe"] if i == 3 else [], att_real_types=["exe"] if i == 3 else [],
                         att_executable=1 if i == 3 else 0, att_macro_capable=0, att_archive_encrypted=0, att_archive_holds_executable=0,
                         att_double_extension=0, att_html=0, att_type_mismatch=0,
                         links_present=i < 8, links_count=2 if i < 8 else 0, links_domains=["evil.example"] if i < 8 else [],
                         links_text_target_mismatch=1 if i < 8 else 0, links_shortened=0, links_lookalike_brands=[], links_ip_literal=0,
                         form_html_forms=0, form_password_inputs=0, form_image_only=False, form_language="en",
                         bulk_list_unsubscribe=False, bulk_esp=None, present_recipient=False,
                         rcpt_sent=None, rcpt_replied=None, rcpt_category=None, hist_author_wrote_to_sender=None))
    # Gmail: 30-31 company mail (Clef), 32 a reply, 33 Gmail "personal", 34 the author's own sent mail
    extra = {30: {}, 31: {"rcpt_category": "promotions"}, 32: {"rcpt_replied": True}, 33: {"rcpt_category": "personal"},
             34: {"rcpt_sent": True}}
    for i, ex in extra.items():
        rows.append({**rows[20], "row_id": i, "prov_source": "gmail_a", "prov_label_family": "", "msg_subject": f"s{i}",
                     "present_recipient": True, "rcpt_sent": False, "rcpt_replied": False, "rcpt_category": "updates",
                     "hist_author_wrote_to_sender": False, **ex})
    d = tmp_path / "dataset" / "rows" / "split=train"
    d.mkdir(parents=True)
    df = pd.DataFrame(rows).drop(columns="split")
    df.to_parquet(d / "part-0.parquet", index=False)
    return str(tmp_path / "dataset")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setattr(label.time, "sleep", lambda s: None)
    fake = Fake()
    srv, url = fake.serve()
    yield fake, url, _dataset(tmp_path), str(tmp_path / "labels")
    srv.shutdown()


def test_state_includes_present_facts_only():
    r = {"msg_subject": "hi", "msg_body": "x" * 9000, "who_from_address": "u_1@a.com", "who_from_domain": "a.com",
         "att_present": True, "att_executable": 1, "att_extensions": ["exe"], "links_present": False, "who_lookalike_brand": None}
    st = label.state_for(r)
    assert st["body"].endswith("[cut]") and len(st["body"]) < 8100
    assert st["facts"]["attachments"] == {"extensions": ["exe"], "executable": 1}
    assert "links" not in st["facts"]
    assert "heldback" not in json.dumps(st) and "rcpt" not in json.dumps(st)
    assert "facts" not in label.state_for({"msg_subject": "a", "msg_body": "b"})


def test_run_retries_resumes_and_reports(env):
    fake, url, ds, out = env
    fake.fail_first = {"s5": [500, 429], "s6": [400]}      # s5 recovers, s6 is a permanent bad request
    base = ["run", ds, out, "--endpoint", url, "--concurrency", "4", "--every", "999"]
    assert label.main(base + ["--limit", "10"]) == 0
    first = len(fake.calls)
    ok, tok = label.done_ids(out)
    assert len(ok) + 1 >= 10 and tok == 100 * len(ok)

    # resume: only the rest are sent, Gmail never
    assert label.main(base) == 0
    sent = {c["subject"] for c in fake.calls[first:]}
    assert not any(s in sent for s in [f"s{i}" for i in range(30, 35)])
    ok, _ = label.done_ids(out)
    assert ok == set(range(30)) - {6}

    # the order is the same shuffled order every time, not source order
    keys = sorted(range(30), key=label.order_key)
    assert keys != list(range(30))

    assert label.main(["finish", ds, out]) == 0
    lab = pd.read_parquet(os.path.join(out, "labels.parquet"))
    assert len(lab) == 29
    assert lab.loc[lab.row_id == 12, "needs_review"].item()
    assert not lab.loc[lab.row_id == 13, "needs_review"].item()
    # Nazario rows 8 and 9 are labelled harmless: Clef and the source disagree
    assert set(lab[lab.source_disagrees].row_id) == {8, 9}
    rev = pd.read_parquet(os.path.join(out, "review.parquet"))
    assert set(rev.row_id) == {8, 9, 12}
    assert lab.loc[lab.row_id == 12, "drop_reason"].item() == "clef_unsure"
    assert lab[lab.row_id != 12].use.all()
    rep = open(os.path.join(out, "report.md")).read()
    assert "1 failed" in rep and "Clef labelled 29 of the 30" in rep


def test_budget_stops_the_run(env):
    fake, url, ds, out = env
    label.main(["run", ds, out, "--endpoint", url, "--concurrency", "1", "--max-tokens", "500", "--every", "999"])
    ok, tok = label.done_ids(out)
    assert 5 <= len(ok) <= 6 and tok >= 500


def test_gmail_conversations_and_sent_never_reach_clef(env):
    fake, url, ds, out = env
    label.main(["run", ds, out, "--endpoint", url, "--gmail", "clef", "--every", "999"])
    ok, _ = label.done_ids(out)
    assert ok == set(range(32))
    assert not {c["subject"] for c in fake.calls} & {"s32", "s33", "s34"}
    label.main(["finish", ds, out, "--gmail", "clef"])
    lab = pd.read_parquet(os.path.join(out, "labels.parquet")).set_index("row_id")
    assert len(lab) == 35
    assert lab.loc[32, "label_source"] == "rule_conversation" and lab.loc[32, "intent"] == "personal_or_work"
    assert lab.loc[33, "label_source"] == "rule_conversation" and lab.loc[33, "needs_review"]
    assert lab.loc[34, "label_source"] == "author" and pd.isna(lab.loc[34, "intent"]) and lab.loc[34, "needs_review"]
    assert lab.loc[30, "label_source"] == "clef"
    assert lab.loc[34, "drop_reason"] == "no_intent" and not lab.loc[34, "use"]
    assert lab.loc[32, "use"]
    assert "Clef labelled 32 of the 32" in open(os.path.join(out, "report.md")).read()


def test_gmail_all_sends_everything(env):
    fake, url, ds, out = env
    label.main(["run", ds, out, "--endpoint", url, "--gmail", "all", "--every", "999"])
    ok, _ = label.done_ids(out)
    assert ok == set(range(35))


def test_changed_questions_refused(env, tmp_path):
    fake, url, ds, out = env
    label.main(["run", ds, out, "--endpoint", url, "--limit", "2", "--every", "999"])
    q = json.load(open(label.QUESTIONS))
    q["bulk"]["instructions"] += " changed"
    p = tmp_path / "q.json"
    p.write_text(json.dumps(q))
    with pytest.raises(SystemExit):
        label.main(["run", ds, out, "--endpoint", url, "--questions", str(p), "--every", "999"])


def test_second_run_on_same_folder_refused(env):
    import fcntl
    fake, url, ds, out = env
    os.makedirs(out, exist_ok=True)
    held = open(os.path.join(out, "run.lock"), "w")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with pytest.raises(SystemExit, match="already writing"):
        label.main(["run", ds, out, "--endpoint", url, "--every", "999"])
    assert not fake.calls


def test_curate_keeps_used_rows_only(env, tmp_path):
    fake, url, ds, out = env
    label.main(["run", ds, out, "--endpoint", url, "--gmail", "clef", "--every", "999"])
    label.main(["finish", ds, out, "--gmail", "clef"])
    cur = str(tmp_path / "curated")
    assert label.main(["curate", ds, out, cur]) == 0
    c = pd.read_parquet(os.path.join(cur, "rows"))
    assert 12 not in set(c.row_id) and 34 not in set(c.row_id)       # unsure, and sent mail with no intent
    assert {32, 33, 0, 13}.issubset(set(c.row_id))
    assert c.label_intent.notna().all() and "msg_body" in c and "label_p_extortion" in c
    assert "Too small to learn" in open(os.path.join(cur, "manifest.md")).read()
    with pytest.raises(SystemExit, match="not empty"):
        label.main(["curate", ds, out, cur])


def test_curate_manifest_counts_intents(env, tmp_path):
    fake, url, ds, out = env
    label.main(["run", ds, out, "--endpoint", url, "--every", "999"])
    label.main(["finish", ds, out])
    cur = str(tmp_path / "curated")
    label.main(["curate", ds, out, cur])
    man = open(os.path.join(cur, "manifest.md")).read()
    assert "| credential_phishing | 8 | 8 |" in man        # 8 'verify' rows, all in train
