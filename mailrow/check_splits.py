"""Check the deduplicated dataset and write an aggregate report (no message content in it).

    python -m mailrow.check_splits ~/data/parsed ~/data/dataset

Fails (exit 1) when:
- the index doesn't hold every parsed row exactly once, or the materialised rows differ from the kept set
- a cluster or an exact text appears in more than one of train, val and test
- a row the plan holds out by time (Nazario 2015+, LLM-generated, newest 10% of a mailbox) is not in test
- the leakage audit finds test rows with a near-duplicate (estimated Jaccard >= 0.7) in train or val
  in more than 0.1% of a 5,000-row sample. The audit recomputes signatures itself and does not use
  the clusters, so it is a check on the clustering, not a restatement of it.
"""
import argparse
import os
import sys
from collections import defaultdict

import duckdb
import numpy as np

from .dedup import BANDS, NEAR, ROWS, signatures

GROUP = "case when split in ('train') then 'train' when split = 'val' then 'val' else 'test' end"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("parsed", nargs="?", default="~/data/parsed")
    ap.add_argument("out", nargs="?", default="~/data/dataset")
    a = ap.parse_args(argv)
    parsed, out = os.path.expanduser(a.parsed), os.path.expanduser(a.out)
    con = duckdb.connect()
    con.execute(f"create view i as select * from '{out}/index.parquet'")
    con.execute(f"create view k as select * from read_parquet('{out}/rows/*/*.parquet', hive_partitioning=true)")
    con.execute(f"create view p as select row_id from read_parquet('{parsed}/*/part-*.parquet', union_by_name=true)")
    q = lambda s: con.execute(s).fetchall()  # noqa: E731
    fail, md = [], ["# Dedup and splits check\n"]

    n_p, = q("select count(*) from p")[0]
    n_i, n_id = q("select count(*), count(distinct row_id) from i")[0]
    missing, = q("select count(*) from p anti join i using (row_id)")[0]
    n_k, n_kid = q("select count(*), count(distinct row_id) from k")[0]
    kept, = q("select count(*) from i where kept")[0]
    md.append(f"Parsed {n_p:,}. Index {n_i:,} ({missing} parsed rows missing). Kept {kept:,}, materialised {n_k:,} ({n_kid:,} distinct).\n")
    if n_i != n_p or n_id != n_i or missing or n_k != kept or n_kid != n_k:
        fail.append("row accounting does not add up")

    straddle, = q(f"select count(*) from (select cluster from i where kept group by 1 having count(distinct {GROUP}) > 1)")[0]
    exact_x, = q(f"select count(*) from (select prov_content_sha256 from k where length(msg_subject)+length(msg_body) >= 30 group by 1 having count(distinct {GROUP}) > 1)")[0]
    md.append(f"Clusters in more than one of train / val / test: {straddle}. Exact texts in more than one: {exact_x}.\n")
    if straddle:
        fail.append(f"{straddle} clusters straddle splits")
    if exact_x:
        fail.append(f"{exact_x} exact texts straddle splits")

    # time holdout: recompute the rule from the rows and compare
    off = q(f"""select count(*) from k where {GROUP} <> 'test' and (
                  prov_source like 'llmgen/%'
               or (prov_family = 'nazario' and (prov_year >= 2015 or regexp_matches(coalesce(prov_file,''), 'phishing-20(1[5-9]|2[0-9])'))))""")[0][0]
    gm = q(f"""with c as (select prov_source s, quantile_cont(epoch(prov_sent_at), 0.9) cut from k where present_recipient group by 1)
               select count(*) from k join c on k.prov_source = c.s where epoch(prov_sent_at) >= c.cut and {GROUP} <> 'test'""")[0][0]
    md.append(f"Rows held out by time but outside test: {off} public, {gm} Gmail.\n")
    if off or gm:
        fail.append(f"time holdout broken: {off} public, {gm} Gmail")

    md.append("\n## Drops\n")
    md.append(_md(con.execute("select source, drop_reason, count(*) n from i where not kept group by 1,2 order by 1,2")))
    md.append("\n## Splits by family\n")
    md.append(_md(con.execute("""select family, count(*) kept, count(*) filter (where split='train') train, count(*) filter (where split='val') val,
                                  count(*) filter (where split='test_time') test_time, count(*) filter (where split='gold') gold,
                                  count(*) filter (where split='gold_cluster') gold_cluster from i where kept group by 1 order by 2 desc""")))
    md.append("\n## Splits by label family\n")
    md.append(_md(con.execute("select split, label_family, count(*) n from i where kept group by 1,2 order by 1,2")))
    md.append("\n## Clusters\n")
    md.append(_md(con.execute("""select case when cluster_size=1 then '1' when cluster_size<=5 then '2-5' when cluster_size<=50 then '6-50'
                                  when cluster_size<=500 then '51-500' else '>500' end size, count(distinct cluster) clusters, count(*) rows
                                  from i where kept group by 1 order by min(cluster_size)""")))
    md.append("\nLargest clusters (sources only):\n")
    md.append(_md(con.execute("""select cluster_size, list(distinct source order by source) sources, any_value(split) split
                                  from i where kept group by cluster, cluster_size order by cluster_size desc limit 10""")))
    conf, = q("select count(*) from i where kept and label_conflict")[0]
    md.append(f"\nKept rows whose exact copies carry conflicting source labels: {conf:,}.\n")

    # independent leakage audit
    rng = np.random.RandomState(7)
    test = con.execute(f"select row_id, msg_subject || ' ' || msg_body t from k where {GROUP} = 'test'").df()
    trainval = con.execute(f"select row_id, msg_subject || ' ' || msg_body t from k where {GROUP} <> 'test'").df()
    sample = test.sample(min(5000, len(test)), random_state=rng)
    s_sig, s_ok = signatures(sample.t.tolist(), os.cpu_count())
    t_sig, t_ok = signatures(trainval.t.tolist(), os.cpu_count())
    buckets = defaultdict(list)
    for j in np.flatnonzero(t_ok):
        for b in range(BANDS):
            buckets[(b, t_sig[j, b * ROWS:(b + 1) * ROWS].tobytes())].append(j)
    leaks = 0
    for i in np.flatnonzero(s_ok):
        cand = {j for b in range(BANDS) for j in buckets.get((b, s_sig[i, b * ROWS:(b + 1) * ROWS].tobytes()), [])[:2000]}
        if cand and max(np.mean(t_sig[j] == s_sig[i]) for j in cand) >= NEAR:
            leaks += 1
    rate = leaks / max(1, s_ok.sum())
    md.append(f"\n## Leakage audit\n\n{s_ok.sum():,} test rows sampled (long enough for MinHash). {leaks} have a near-duplicate "
              f"(estimated Jaccard >= {NEAR}) in train or val: {rate:.3%}.\n")
    if rate > 0.001:
        fail.append(f"leakage audit {rate:.3%} over 0.1%")
    md.append("\n## Result\n\n" + ("PASS" if not fail else "FAIL:\n" + "\n".join(f"- {f}" for f in fail)) + "\n")
    text = "\n".join(md)
    open(os.path.join(out, "report.md"), "w").write(text)
    print(text)
    return 1 if fail else 0


def _md(cur):
    cols = [d[0] for d in cur.description]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in cur.fetchall():
        lines.append("| " + " | ".join("" if v is None else (f"{v:,}" if isinstance(v, int) else str(v)) for v in r) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
