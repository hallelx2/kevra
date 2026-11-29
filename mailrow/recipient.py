"""Second pass over the Gmail rows: the recipient's history with each sender, and replies.

    python -m mailrow.recipient ~/data/parsed

For every received message (not the author's own sent mail), computed from earlier messages only,
so nothing about the message itself or the future leaks into its features:

    hist_prior_from_sender        messages from this sender before this one
    hist_prior_from_domain        messages from this sender's domain before this one
    hist_first_from_sender        true when it is the first ever
    hist_prior_read_share         share of those earlier messages the recipient has read
    hist_prior_replied_share      share of those earlier messages the recipient replied to
    hist_prior_spam_share         share of those earlier messages that sit in Spam
    hist_author_wrote_to_sender   the author had sent mail to this address before this message

and one label (not a feature, it looks forward in time):

    rcpt_replied                  the author sent a message in the same thread after this one

Writes <folder>/<gmail source>/recipient.parquet keyed by row_id.
Reads are per-account: one mailbox's history never mixes with another's.
"""
import glob
import os
import sys

import duckdb


def run(folder):
    folder = os.path.expanduser(folder)
    con = duckdb.connect()
    for d in sorted(glob.glob(os.path.join(folder, "gmail_*"))):
        src = os.path.basename(d)
        con.execute(f"""
        create or replace temp table m as
        select row_id, prov_thread_id thread, prov_sent_at t, who_from_address sender, who_from_domain dom,
               rcpt_sent is_sent, rcpt_unread unread, rcpt_spam spam, who_to_addresses to_hashes
        from read_parquet('{d}/part-*.parquet')""")
        con.execute("""
        create or replace temp table replied as
        select r.row_id, bool_or(s.row_id is not null) replied
        from m r left join m s on s.thread = r.thread and s.is_sent and s.t > r.t
        where not r.is_sent group by r.row_id""")
        con.execute("""
        create or replace temp table recv as
        select m.*, coalesce(replied.replied, false) replied from m left join replied using (row_id) where not is_sent""")
        con.execute("""
        create or replace temp table wrote as
        select addr, min(t) first_t from (select unnest(to_hashes) addr, t from m where is_sent) group by addr""")
        out = os.path.join(d, "recipient.parquet")
        con.execute(f"""
        copy (
          select r.row_id,
            count(*) over ws - 1                                            as hist_prior_from_sender,
            count(*) over wd - 1                                            as hist_prior_from_domain,
            (count(*) over ws) = 1                                          as hist_first_from_sender,
            coalesce((sum((not unread)::int) over wsp) / nullif(count(*) over wsp, 0), 0)::double  as hist_prior_read_share,
            coalesce((sum(replied::int) over wsp) / nullif(count(*) over wsp, 0), 0)::double       as hist_prior_replied_share,
            coalesce((sum(spam::int) over wsp) / nullif(count(*) over wsp, 0), 0)::double          as hist_prior_spam_share,
            coalesce(w.first_t < r.t, false)                                as hist_author_wrote_to_sender,
            r.replied                                                       as rcpt_replied
          from recv r left join wrote w on w.addr = r.sender
          window ws as (partition by sender order by t, row_id rows between unbounded preceding and current row),
                 wd as (partition by dom order by t, row_id rows between unbounded preceding and current row),
                 wsp as (partition by sender order by t, row_id rows between unbounded preceding and 1 preceding)
        ) to '{out}' (format parquet, compression zstd)""")
        n, first, rep = con.execute(f"select count(*), avg(hist_first_from_sender::int), avg(rcpt_replied::int) from '{out}'").fetchone()
        print(f"{src}: {n:,} received messages, {first:.1%} first from their sender, {rep:.1%} replied to")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "~/data/parsed")
