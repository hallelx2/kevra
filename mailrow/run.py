"""Parse every source in parallel and write parquet.

    python -m mailrow.run [--out ~/data/parsed] [--only gmail_a,trec05] [--workers 8] [--limit N]

Writes <out>/<source>/part-NNNNN.parquet, <out>/errors.jsonl (one line per message that could
not be parsed, with the reason) and <out>/manifest.json (messages read, rows written, errors,
per unit). Re-running replaces the output of the units it runs.
"""
import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.parquet as pq

from . import sources
from .context import Context
from .message import build_row, from_fields, parse_bytes

_ctx = None


def _init():
    global _ctx
    _ctx = Context()


def parse_item(kind, payload, meta, ctx):
    if kind == "raw":
        msg = parse_bytes(payload)
        return build_row(msg, ctx, source=meta["source"], source_id=meta["source_id"],
                         label_original=meta.get("label_original", ""), label_family=meta.get("label_family", ""),
                         sent_at=meta.get("sent_at"), extra=meta.get("extra"), raw_size=len(payload), structured=True)
    msg, when = from_fields(**payload)
    return build_row(msg, ctx, source=meta["source"], source_id=meta["source_id"],
                     label_original=meta.get("label_original", ""), label_family=meta.get("label_family", ""),
                     sent_at=when, extra=meta.get("extra"), raw_size=len(payload.get("body") or ""), structured=False)


def _sample_unit(task):
    slug, reader, args, limit = task
    rows = []
    for n, (kind, payload, meta) in enumerate(sources.read(reader, args)):
        if n >= limit:
            break
        try:
            rows.append(parse_item(kind, payload, meta, _ctx))
        except Exception:  # noqa: BLE001 - schema sampling only; real runs record errors
            pass
    return schema_from(rows)


def write_schema(units, workers, limit):
    merged = {}
    with Pool(workers, initializer=_init) as pool:
        for types in pool.imap_unordered(_sample_unit, [(s, r, a, limit) for _, s, r, a in units]):
            for k, t in types.items():
                if merged.get(k) is None:
                    merged[k] = t
    names = {pa.bool_(): "bool", pa.int64(): "int64", pa.float64(): "double", pa.string(): "string",
             pa.list_(pa.string()): "list<string>", pa.timestamp("us", tz="UTC"): "timestamp"}
    out = {k: names[t] if t is not None else "string" for k, t in merged.items()}
    json.dump(out, open(SCHEMA_PATH, "w"), indent=1)
    print(f"wrote {len(out)} columns to {SCHEMA_PATH}")
    return 0


def schema_from(rows):
    """One schema for every part: the union of keys, typed from the first non-empty value seen."""
    types = {}
    for r in rows:
        for k, v in r.items():
            if k in types and types[k] is not None:
                continue
            types[k] = _type(v)
    return types


def _type(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return pa.bool_()
    if isinstance(v, int):
        return pa.int64()
    if isinstance(v, float):
        return pa.float64()
    if isinstance(v, datetime):
        return pa.timestamp("us", tz="UTC")
    if isinstance(v, (list, tuple)):
        return pa.list_(pa.string())
    return pa.string()


def run_unit(task):
    slug, reader, args, out_dir, unit_no, limit = task
    rows, errors, n = [], [], 0
    t0 = time.time()
    try:
        for kind, payload, meta in sources.read(reader, args):
            n += 1
            if limit and n > limit:
                n -= 1
                break
            try:
                rows.append(parse_item(kind, payload, meta, _ctx))
            except Exception as e:  # noqa: BLE001 - recorded, counted, never silent
                errors.append({"source": meta.get("source"), "source_id": meta.get("source_id"),
                               "error": f"{type(e).__name__}: {e}"[:500],
                               "where": traceback.format_exc(limit=-3)[-800:]})
    except Exception as e:  # noqa: BLE001 - the unit's reader itself failed
        errors.append({"source": slug, "source_id": f"unit {unit_no}", "error": f"reader {type(e).__name__}: {e}"[:500],
                       "where": traceback.format_exc(limit=-3)[-800:]})
    path = None
    if rows:
        d = os.path.join(out_dir, slug.replace("/", "__"))
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"part-{unit_no:05d}.parquet")
        mismatches = {}
        pq.write_table(_table(rows, mismatches), path, compression="zstd")
    else:
        mismatches = {}
    return {"unit": unit_no, "source": slug, "reader": reader, "read": n, "rows": len(rows), "errors": errors,
            "path": path, "seconds": round(time.time() - t0, 1), "type_mismatches": mismatches}


# every column, with its type, fixed so that all parts share one schema
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "schema.json")


def _table(rows, mismatches=None):
    """Rows -> table on the fixed schema. A value of the wrong type is a bug, so it is not silently
    cast: the row's value is set to null and counted per column in `mismatches`, which the manifest keeps."""
    fixed = json.load(open(SCHEMA_PATH))
    fields = [pa.field(k, _from_name(t)) for k, t in fixed.items()]
    unknown = sorted({k for r in rows for k in r} - set(fixed))
    if unknown:
        raise KeyError(f"columns missing from schema.json: {unknown}")
    ok = {"bool": (bool,), "int64": (int,), "double": (float, int), "string": (str,), "list<string>": (list, tuple),
          "timestamp": (datetime,)}
    for r in rows:
        for k, v in r.items():
            t = fixed[k]
            if v is None or (isinstance(v, ok[t]) and not (t in ("int64", "double") and isinstance(v, bool))):
                if t == "list<string>" and v and not all(isinstance(x, str) for x in v):
                    r[k] = [str(x) for x in v]
                continue
            if mismatches is not None:
                mismatches[f"{k}:{type(v).__name__}"] = mismatches.get(f"{k}:{type(v).__name__}", 0) + 1
            r[k] = None
    return pa.Table.from_pylist(rows, schema=pa.schema(fields))


def _from_name(t):
    return {"bool": pa.bool_(), "int64": pa.int64(), "double": pa.float64(), "string": pa.string(),
            "list<string>": pa.list_(pa.string()), "timestamp": pa.timestamp("us", tz="UTC")}[t]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/data/parsed"))
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="messages per unit, for a quick trial")
    ap.add_argument("--write-schema", action="store_true",
                    help="parse --limit messages of every unit (default 200) and write mailrow/schema.json")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    only = {s for s in a.only.split(",") if s}
    units = [(i, *u) for i, u in enumerate(sources.units()) if not only or u[0] in only or u[1] in only]
    if a.write_schema:
        return write_schema(units, a.workers, a.limit or 200)
    tasks = [(slug, reader, args, a.out, i, a.limit) for i, slug, reader, args in units]
    slugs = {t[0].replace("/", "__") for t in tasks}
    for s in slugs:                                    # a rerun replaces that source's parts
        d = os.path.join(a.out, s)
        for f in (os.listdir(d) if os.path.isdir(d) else []):
            os.remove(os.path.join(d, f))
    err_path = os.path.join(a.out, "errors.jsonl")
    kept = []
    if os.path.exists(err_path):
        kept = [ln for ln in open(err_path) if json.loads(ln).get("source", "").replace("/", "__") not in slugs]
    print(f"{len(tasks)} units, {a.workers} workers", flush=True)
    t0 = time.time()
    results = []
    with Pool(a.workers, initializer=_init) as pool, open(err_path, "w") as errf:
        errf.writelines(kept)
        for r in pool.imap_unordered(run_unit, tasks):
            for e in r.pop("errors"):
                errf.write(json.dumps(e) + "\n")
                r.setdefault("error_count", 0)
                r["error_count"] += 1
            r.setdefault("error_count", 0)
            results.append(r)
            done = sum(x["read"] for x in results)
            print(f"  {len(results)}/{len(tasks)} units  {done} messages  {done / (time.time() - t0):.0f}/s  "
                  f"[{r['source']} {r['rows']}/{r['read']} err {r['error_count']}]"
                  + (f" TYPE MISMATCH {r['type_mismatches']}" if r["type_mismatches"] else ""), flush=True)
    man_path = os.path.join(a.out, "manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
    for r in results:
        manifest[f"{r['reader']}:{r['unit']}:{r['source']}"] = r
    json.dump(manifest, open(man_path, "w"), indent=1, default=str)
    tot = {k: sum(r[k] for r in results) for k in ("read", "rows", "error_count")}
    print(f"done in {time.time() - t0:.0f}s: {tot}", flush=True)
    return 0 if tot["read"] == tot["rows"] + tot["error_count"] else 1


if __name__ == "__main__":
    sys.exit(main())
