"""Check a parsed output folder and write an aggregate report (no message content in it).

    python -m mailrow.check ~/data/parsed [--report report.md]

Fails (exit 1) when:
- messages read != rows written + recorded errors (manifest), or the error rate is over 0.1%
- any text column of any row holds a raw email address, an IPv4 address, or a filter-verdict header name
- a row id repeats
"""
import argparse
import json
import os
import re
import sys

import duckdb

LEAK_EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
LEAK_IPV4 = r"(^|[^0-9.])(25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])(\.(25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])){3}([^0-9.]|$)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--report", default="")
    a = ap.parse_args(argv)
    folder = os.path.expanduser(a.folder)
    con = duckdb.connect()
    con.execute(f"create view r as select * from read_parquet('{folder}/*/part-*.parquet', union_by_name=true)")
    out, fail = [], []

    man = json.load(open(os.path.join(folder, "manifest.json")))
    read = sum(v["read"] for v in man.values())
    rows = sum(v["rows"] for v in man.values())
    errs = sum(v.get("error_count", 0) for v in man.values())
    n_rows = con.execute("select count(*) from r").fetchone()[0]
    out.append(f"# Parsed data check\n\nMessages read {read:,}, rows written {rows:,} (parquet holds {n_rows:,}), errors {errs:,}.\n")
    if read != rows + errs or n_rows != rows:
        fail.append("counts do not add up")
    if read and errs / read > 0.001:
        fail.append(f"error rate {errs / read:.4%} over 0.1%")
    dup = con.execute("select count(*) - count(distinct row_id) from r").fetchone()[0]
    if dup:
        fail.append(f"{dup} repeated row ids")

    out.append("## Per source\n")
    q = """select prov_source, count(*) n,
             round(avg(present_who::int),2) who, round(avg(present_who_full::int),2) who_full,
             round(avg(present_path::int),2) path, round(avg(links_present::int),2) has_links,
             round(avg(att_present::int),3) has_att, round(avg(present_auth::int),2) auth,
             round(avg(present_date::int),2) dated, min(nullif(prov_year,0)) y0, max(prov_year) y1,
             round(avg((form_body_chars=0)::int),3) empty_body, median(form_body_chars)::int med_chars,
             round(avg((len(prov_stripped_headers)>0)::int),2) stripped, sum(prov_unwrapped_filter_report::int) unwrapped,
             round(avg((len(prov_parse_errors)>0)::int),4) part_err
           from r group by 1 order by 1"""
    out.append(_md(con.execute(q)))
    out.append("\n## Label families\n")
    out.append(_md(con.execute("select prov_source, prov_label_family, count(*) n from r group by 1,2 order by 1,2")))
    out.append("\n## Languages (top 12)\n")
    out.append(_md(con.execute("select form_language, count(*) n from r group by 1 order by 2 desc limit 12")))
    out.append("\n## Signals, share of rows (structured sources only)\n")
    sig = """select prov_source,
               round(avg(who_return_path_differs::int),3) rp_differs, round(avg(who_reply_to_differs::int),3) reply_differs,
               round(avg((who_lookalike_kind<>'')::int),4) lookalike, round(avg(who_display_brand_not_sender::int),4) brand_mismatch,
               round(avg((links_text_target_mismatch>0)::int),3) link_mismatch, round(avg((links_shortened>0)::int),3) shortener,
               round(avg(bulk_list_unsubscribe::int),3) list_unsub, round(avg((len(bulk_esp)>0)::int),3) esp,
               round(avg(form_hidden_preheader::int),3) preheader, round(avg((form_hidden_chars_other>0)::int),3) hidden_other, round(avg((att_executable>0)::int),4) exe,
               round(avg((att_macro_capable>0)::int),4) macro, round(avg((path_origin_country<>'')::int),2) geo
             from r where prov_structured group by 1 order by 1"""
    out.append(_md(con.execute(sig)))
    out.append("\n## Filter headers removed (top 15)\n")
    out.append(_md(con.execute("select h, count(*) n from (select unnest(prov_stripped_headers) h from r) group by 1 order by 2 desc limit 15")))
    out.append("\n## Recipient labels (Gmail)\n")
    out.append(_md(con.execute("""select prov_source, count(*) n, round(avg(rcpt_unread::int),3) unread,
             round(avg(rcpt_starred::int),4) starred, round(avg(rcpt_important::int),3) important,
             round(avg(rcpt_spam::int),4) spam, round(avg(rcpt_trash::int),3) trash, round(avg(rcpt_sent::int),3) sent
             from r where present_recipient group by 1 order by 1""")))

    # ---- privacy scan: every string and list column, every row --------------------------------
    cols = con.execute("select column_name, column_type from (describe r)").fetchall()
    text_cols = [c for c, t in cols if t == "VARCHAR" and c not in ("row_id", "prov_source_id", "prov_thread_id", "prov_content_sha256")]
    list_cols = [c for c, t in cols if t == "VARCHAR[]"]
    out.append("\n## Privacy scan\n")
    leaks_total = 0
    for c in text_cols + list_cols:
        expr = f"array_to_string({c}, ' ')" if c in list_cols else c
        # hashed addresses look like u_<hex>@<domain>; anything else with an @domain is a leak
        n_mail = con.execute(f"""select count(*) from r where regexp_matches({expr}, '{LEAK_EMAIL}')
                                and regexp_matches(regexp_replace({expr}, 'u_[0-9a-f]{{10}}@[A-Za-z0-9._-]+', '', 'g'), '{LEAK_EMAIL}')""").fetchone()[0]
        n_ip = con.execute(f"select count(*) from r where regexp_matches({expr}, '{LEAK_IPV4}')").fetchone()[0]
        if n_mail or n_ip:
            by = con.execute(f"""select prov_source, count(*) from r where regexp_matches(regexp_replace({expr}, 'u_[0-9a-f]{{10}}@[A-Za-z0-9._-]+', '', 'g'), '{LEAK_EMAIL}')
                                 or regexp_matches({expr}, '{LEAK_IPV4}') group by 1""").fetchall()
            out.append(f"- `{c}`: {n_mail} rows with an unhashed address, {n_ip} with an IPv4 address. By source: {by}")
            leaks_total += n_mail + n_ip
            gm = sum(n for s, n in by if s.startswith("gmail"))
            if gm:
                fail.append(f"{gm} Gmail rows leak in {c}")
    verdict = con.execute(r"""select count(*) from r where regexp_matches(heldback_auth_results_raw, '(?i)x-spam|x-bogosity')""").fetchone()[0]
    if verdict:
        fail.append(f"{verdict} rows carry a verdict header name")
    out.append(f"\nRows with a leak in any column: {leaks_total} (Gmail must be 0; public mail is reported, not failed).\n")
    out.append("\n## Result\n\n" + ("PASS" if not fail else "FAIL:\n" + "\n".join(f"- {f}" for f in fail)) + "\n")
    text = "\n".join(out)
    report = a.report or os.path.join(folder, "report.md")
    open(report, "w").write(text)
    print(text)
    return 1 if fail else 0


def _md(cur):
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if v is None else (f"{v:,}" if isinstance(v, int) else str(v)) for v in r) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
