"""The recipient-history pass uses earlier messages only, per sender, and finds replies in threads."""
from datetime import datetime, timedelta, timezone

import duckdb
import pyarrow.parquet as pq
import pytest

from mailrow import recipient
from mailrow.context import Context
from mailrow.message import build_row, parse_bytes
from mailrow.run import _table

T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    return Context(ref_dir=str(tmp_path_factory.mktemp("noref")), key=b"test-key")


def mk(ctx, i, frm, to, thread, hours, *, sent=False, unread=False, spam=False):
    raw = f"From: {frm}\nTo: {to}\nSubject: m{i}\n\nbody {i}".encode()
    extra = {"prov_thread_id": thread, "rcpt_sent": sent, "rcpt_unread": unread, "rcpt_spam": spam,
             "rcpt_inbox": not sent, "present_recipient": True}
    return build_row(parse_bytes(raw), ctx, source="gmail_t", source_id=str(i), sent_at=T0 + timedelta(hours=hours),
                     extra=extra)


def test_history_and_replies(ctx, tmp_path):
    me, bob, eve = "me@home.example", "bob@work.example", "eve@scam.example"
    rows = [
        mk(ctx, 1, bob, me, "t1", 0, unread=False),          # first from bob, read
        mk(ctx, 2, me, bob, "t1", 1, sent=True),              # author replies in t1
        mk(ctx, 3, bob, me, "t2", 2, unread=True),            # second from bob: 1 prior, read share 1.0, replied share 1.0
        mk(ctx, 4, eve, me, "t3", 3, unread=True, spam=True), # first from eve
        mk(ctx, 5, eve, me, "t4", 4, unread=True),            # second from eve: prior spam share 1.0
    ]
    d = tmp_path / "gmail_t"
    d.mkdir()
    pq.write_table(_table(rows), d / "part-00000.parquet")
    recipient.run(str(tmp_path))
    got = {r[0]: r[1:] for r in duckdb.sql(f"""select row_id, hist_prior_from_sender, hist_first_from_sender,
        hist_prior_read_share, hist_prior_replied_share, hist_prior_spam_share, hist_author_wrote_to_sender, rcpt_replied
        from '{d}/recipient.parquet'""").fetchall()}
    assert "gmail_t:2" not in got                                  # the author's own mail gets no row
    assert got["gmail_t:1"] == (0, True, 0.0, 0.0, 0.0, False, True)
    assert got["gmail_t:3"] == (1, False, 1.0, 1.0, 0.0, True, False)
    assert got["gmail_t:4"] == (0, True, 0.0, 0.0, 0.0, False, False)
    assert got["gmail_t:5"] == (1, False, 0.0, 0.0, 1.0, False, False)
