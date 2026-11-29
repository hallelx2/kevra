"""Classical baselines on the curated set (training-plan.md sections 8 and 10, step 6).

    python -m mailrow.baseline ~/data/curated ~/data/baselines/xgb [--tasks intent,bulk,presence,source]

Four XGBoost models, all on the same features (mailrow/features.py) and the same splits:

- intent    the ten intents, Clef's confident label as the target
- bulk      sent in bulk or not (Clef's bulk probability at 0.5)
- presence  the shortcut test: intent from the presence flags alone, no content. A high score means the
            data carries a shortcut (which groups a source has) rather than intent.
- source    the second shortcut test: which corpus family a row came from, from the same inputs the
            intent model sees. A high score means the inputs give the source away, so the intent model
            could lean on it. Compare with the majority-class score next to it.

Held out by source (--holdout ceas08,...): every row whose near-duplicate cluster touches a named corpus family
(dedup.py cluster_families) leaves train and val and is scored as held_val and held_train, so no near-copy
of a held row is trained on. The test splits are left as they are.

Source-blind features (--blind): what tells the corpus apart is taken out of the inputs (features.py,
"Source-blind mode"), and the features dropped for it are listed in metrics.json and the report.

Trained on train, stopped early on val, a temperature fitted on val, then scored on every split. Writes
<out>/<task>/{metrics.json, preds.parquet, model.ubj} and <out>/report.md.

Every score here is agreement with Clef, not with a person: the gold split holds Clef labels until the
author hand-labels it.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from mailrow import metrics
from mailrow.features import BLIND_FLOOR, BLIND_RATIO, PRESENCE_ONLY, Featurizer
from mailrow.label import HARMFUL, INTENTS

CLASSES = [i for i in INTENTS if i != "unclear"]


def mem():
    """Resident memory of this process, for the logs."""
    try:
        import resource
        return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB peak RAM"
    except Exception:
        return ""


def progress_callback(log, every, total):
    import xgboost as xgb

    class Progress(xgb.callback.TrainingCallback):
        def __init__(self):
            self.t0 = time.time()

        def after_iteration(self, model, epoch, evals_log):
            if epoch % every == 0:
                val = {k: v[-1] for d in evals_log.values() for k, v in d.items()}
                per = (time.time() - self.t0) / (epoch + 1)
                log(f"  round {epoch + 1}/{total} val {', '.join(f'{k} {v:.4f}' for k, v in val.items())}, "
                    f"{per:.2f} s/round, at most {per * (total - epoch - 1) / 60:.0f} min left (early stopping usually ends sooner), {mem()}")
            return False
    return Progress()
EVAL_SPLITS = ("val", "test_time", "gold_cluster", "gold", "held_val", "held_train")
TASKS = ("intent", "bulk", "presence", "source")


def load(curated, limit=None):
    # Each split is read on its own and then stacked. Read as one dataset, newer pyarrow refuses a column
    # that is all-null (type null) in one split and true/false in another (Kaggle, 25 Nov 2026).
    import glob
    parts = []
    for d in sorted(glob.glob(os.path.join(os.path.expanduser(curated), "rows", "split=*"))):
        part = pd.read_parquet(d)
        part["split"] = d.rsplit("split=", 1)[1]
        parts.append(part)
        print(f"{time.strftime('%H:%M:%S')}   read {part.split.iloc[0] if len(part) else d}: {len(part):,} rows, {len(part.columns)} columns", flush=True)
    if not parts:
        raise SystemExit(f"no split folders under {curated}/rows")
    df = pd.concat(parts, ignore_index=True)
    if limit:
        rng = np.random.default_rng(0)
        keep = np.concatenate([rng.permutation(ix)[:limit] for ix in df.groupby("split").indices.values()])
        df = df.iloc[np.sort(keep)]
    return df.reset_index(drop=True)


def hold_out(df, families, log=print):
    """Move every train or val row whose cluster touches one of `families` to held_val / held_train."""
    if "cluster_families" not in df.columns:
        raise SystemExit("--holdout needs the cluster_families column (dedup.py)")
    fams = df.cluster_families.map(lambda v: set(v) if v is not None and not isinstance(v, float) else set())
    known = set().union(*fams)
    if set(families) - known:
        raise SystemExit(f"--holdout names families not in the data: {sorted(set(families) - known)}; known {sorted(known)}")
    m = fams.map(lambda f: bool(f & set(families))).to_numpy() & df.split.isin(["train", "val"]).to_numpy()
    df = df.copy()
    df.loc[m, "split"] = "held_" + df.loc[m, "split"]
    log(f"held out by source: {','.join(families)}; " + ", ".join(f"{s} {n:,}" for s, n in df[m].split.value_counts().items()))
    return df


def class_weights(y, k):
    """Square root of inverse frequency, so rare intents count more without drowning the common ones."""
    counts = np.bincount(y, minlength=k).astype(float)
    w = np.where(counts > 0, np.sqrt(counts.max() / np.maximum(counts, 1)), 0)
    return w[y]


def target(df, task):
    if task in ("intent", "presence"):
        return CLASSES, df.label_intent.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if task == "bulk":
        return ["not_bulk", "bulk"], (df.label_bulk_p.fillna(0) >= 0.5).astype(int).to_numpy()
    fams = sorted(df.prov_family.fillna("unknown").unique())
    return fams, df.prov_family.fillna("unknown").map({c: i for i, c in enumerate(fams)}).to_numpy()


def train_one(task, df, feats, args, log):
    import xgboost as xgb
    classes, y = target(df, task)
    tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
    X = feats[task]
    k_all = len(classes)
    # A class with no training rows can't be learned, and XGBoost starts it at log(0) = minus infinity, which
    # broke every round of the source model (the LLM-generated set is test-only, 25 Nov 2026). Such classes
    # are left out of training, get probability 0, and their rows are counted as unseen rather than scored.
    present = np.flatnonzero(np.bincount(y[tr], minlength=k_all) > 0)
    unseen = [classes[c] for c in range(k_all) if c not in set(present)]
    remap = np.full(k_all, -1)
    remap[present] = np.arange(len(present))
    y_all, y = y, remap[y]
    if unseen:
        log(f"{task}: no training rows for {unseen}; trained on {len(present)} classes, their rows reported as unseen")
    k = len(present)
    counts = np.bincount(y[tr], minlength=k)
    log(f"{task}: {k} classes, train {tr.sum():,} rows, val {va.sum():,} rows, {X.shape[1]:,} features, "
        f"{X.nnz / max(X.shape[0], 1):.0f} non-zero per row, device {args.device}")
    log(f"  train counts: " + ", ".join(f"{c} {n:,}" for c, n in zip(classes, counts)))
    params = {"tree_method": "hist", "max_depth": args.depth, "eta": args.eta, "subsample": 0.8,
              "colsample_bytree": 0.5, "min_child_weight": 2, "nthread": args.threads, "seed": 0,
              # Histogram memory is nodes x features x bins x 16 bytes. With ~60,000 sparse text features,
              # 256 bins and the default node cache, deep multi-class trees needed over 32 GB and were killed
              # (25 Nov 2026). 64 bins is plenty for TF-IDF values and the cache cap bounds the rest.
              "max_bin": args.max_bin, "max_cached_hist_node": args.hist_cache, "device": args.device}
    if k_all == 2:
        params.update(objective="binary:logistic", eval_metric="logloss")
    else:
        params.update(objective="multi:softprob", num_class=k, eval_metric="mlogloss")
    t0 = time.time()
    dtr = xgb.DMatrix(X[tr], label=y[tr], weight=class_weights(y[tr], k) if task != "source" else None)
    dva = xgb.DMatrix(X[va], label=y[va])
    t0 = time.time()
    log(f"  matrices built in {time.time() - t0:.0f}s, {mem()}, training up to {args.rounds} rounds")
    booster = xgb.train(params, dtr, args.rounds, evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False,
                        callbacks=[progress_callback(log, args.log_every, args.rounds)])
    log(f"{task}: {booster.best_iteration + 1} rounds in {time.time() - t0:.0f}s")

    def proba(mask, full=False):
        p = booster.predict(xgb.DMatrix(X[mask]), iteration_range=(0, booster.best_iteration + 1))
        p = np.column_stack([1 - p, p]) if k_all == 2 else p
        if not full:
            return p
        out = np.zeros((len(p), k_all), dtype=p.dtype)
        out[:, present] = p
        return out

    va_seen = va & (y >= 0)
    pv = proba(va_seen)
    majority = np.bincount(y[va_seen], minlength=k).max() / va_seen.sum()
    if booster.best_iteration + 1 < 5 and (pv.argmax(1) == y[va_seen]).mean() <= majority + 0.005:
        raise SystemExit(f"{task}: training stopped after {booster.best_iteration + 1} rounds and only matches the "
                         f"majority class ({majority:.3f}). That is a broken run (often out of memory), not a result.")
    t = metrics.temperature(y[va_seen], pv)
    log(f"  temperature {t:.3f} (above 1 means the raw model was overconfident)")
    harmful = HARMFUL if task in ("intent", "presence") else ()
    res = {"task": task, "classes": classes, "unseen_in_train": unseen, "rounds": booster.best_iteration + 1, "temperature": t,
           "features": int(X.shape[1]), "holdout": args.holdout, "blind": args.blind and task != "presence",
           "dropped_for_blind": feats.get("dropped", {}).get(task, []), "splits": {}}
    preds = []
    for s in ("train",) + EVAL_SPLITS:
        in_split = (df.split == s).to_numpy()
        m = in_split & (y >= 0)
        if not m.any():
            continue
        p = proba(m, full=True)
        pc = np.zeros_like(p)
        pc[:, present] = metrics.scale(p[:, present], t)
        r = metrics.summary(y_all[m], pc, classes, harmful)
        r["unseen_rows"] = int((in_split & (y < 0)).sum())
        extra = f" (+{r['unseen_rows']:,} unseen)" if r["unseen_rows"] else ""
        log(f"  {s}: n {m.sum():,}{extra} accuracy {r['accuracy']:.4f} macro-F1 {r['macro_f1'] or 0:.3f} "
            f"harmful recall {r['harmful_recall'] if r['harmful_recall'] is not None else float('nan'):.3f} ECE {r['ece']:.4f}")
        r["ece_raw"] = metrics.ece(y_all[m], p)
        r["majority"] = float(np.bincount(y_all[m]).max() / m.sum())
        res["splits"][s] = r
        if s != "train":
            preds.append(pd.DataFrame({"row_id": df.row_id[m].to_numpy(), "split": s, "y": y_all[m],
                                       **{f"p_{c}": pc[:, i] for i, c in enumerate(classes)}}))
    gain = booster.get_score(importance_type="total_gain")
    names = feats["names"][task]
    top = sorted(gain.items(), key=lambda kv: -kv[1])[:30]
    res["top_features"] = [(names[int(f[1:])] if f.startswith("f") and f[1:].isdigit() else f, round(g, 1)) for f, g in top]
    d = os.path.join(args.out, task)
    os.makedirs(d, exist_ok=True)
    booster.save_model(os.path.join(d, "model.ubj"))
    pd.concat(preds).to_parquet(os.path.join(d, "preds.parquet"), index=False)
    json.dump(res, open(os.path.join(d, "metrics.json"), "w"), indent=1, default=float)
    return res


def _f(v, pct=False):
    if v is None:
        return "–"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def report(results, n_rows, out):
    md = ["# Baselines: XGBoost\n",
          f"{n_rows:,} curated rows. Every score is agreement with Clef's confident labels, not with a person. "
          "Probabilities are temperature-scaled on val; `ECE raw` is before scaling.\n"]
    for r in results:
        unseen = (f" Not in training, so not scored: {', '.join(r['unseen_in_train'])} "
                  f"({sum(m.get('unseen_rows', 0) for m in r['splits'].values()):,} rows).") if r.get("unseen_in_train") else ""
        md += [f"\n## {r['task']}\n", f"{r['features']:,} features, {r['rounds']} rounds, temperature {r['temperature']:.2f}.{unseen}\n",
               "| split | n | accuracy | majority | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for s, m in r["splits"].items():
            md.append(f"| {s} | {m['n']:,} | {_f(m['accuracy'], 1)} | {_f(m['majority'], 1)} | {_f(m['macro_f1'])} | "
                      f"{_f(m['harmful_recall'], 1)} | {_f(m['harmless_called_harmful'], 1)} | {_f(m['ece'])} | {_f(m['ece_raw'])} | {_f(m['brier'])} |")
        if r["task"] in ("intent", "presence"):
            md += ["\nPer intent, recall / precision (support):\n", "| intent | " + " | ".join(s for s in r["splits"] if s != "train") + " |",
                   "|---|" + "---|" * (len(r["splits"]) - 1)]
            for c in r["classes"]:
                cells = []
                for s, m in r["splits"].items():
                    if s == "train":
                        continue
                    pc = m["per_class"][c]
                    cells.append(f"{_f(pc['recall'], 1)} / {_f(pc['precision'], 1)} ({pc['support']:,})" if pc["support"] else "–")
                md.append(f"| {c} | " + " | ".join(cells) + " |")
        md += ["\nTop features by gain: " + ", ".join(f"`{n}`" for n, _ in r["top_features"][:15]) + "\n"]
        if r.get("holdout"):
            md += [f"\nHeld out by source: {', '.join(r['holdout'])}. held_val and held_train are those families' rows.\n"]
        if r.get("blind"):
            d = r.get("dropped_for_blind", [])
            md += [f"\nSource-blind inputs. {len(d):,} features dropped for saying more about the corpus (within an intent) than about the intent; "
                   "the strongest: " + ", ".join(f"`{n}` {v}" for n, v in d[:20]) + "\n"]
    text = "\n".join(md) + "\n"
    open(os.path.join(out, "report.md"), "w").write(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("curated")
    ap.add_argument("out")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, help="rows per split, for a quick run")
    ap.add_argument("--rounds", type=int, default=2000)
    # 6, not 8: on a 15 GB T4 the per-node histograms of depth-8 trees over ~60,000 features ran out of
    # memory (intent, bulk) or silently stopped learning after 2 rounds (source), 25 Nov 2026.
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--text-features", type=int, default=50000)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--max-bin", type=int, default=64)
    ap.add_argument("--hist-cache", type=int, default=64)
    ap.add_argument("--device", default="cpu", help="cuda on a Kaggle GPU")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--log-every", type=int, default=10, help="log every N boosting rounds")
    ap.add_argument("--holdout", default="", help="corpus families to hold out of train and val, comma-separated")
    ap.add_argument("--blind", action="store_true", help="source-blind inputs (features.py)")
    ap.add_argument("--blind-ratio", type=float, default=BLIND_RATIO,
                    help="drop a feature whose family information within an intent exceeds this x its intent information")
    ap.add_argument("--blind-floor", type=float, default=BLIND_FLOOR, help="...and is above this many bits")
    args = ap.parse_args(argv)
    args.holdout = sorted(f for f in args.holdout.split(",") if f)
    args.out = os.path.expanduser(args.out)
    os.makedirs(args.out, exist_ok=True)
    log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)  # noqa: E731
    tasks = [t for t in args.tasks.split(",") if t]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise SystemExit(f"unknown tasks {sorted(unknown)}")
    df = load(args.curated, args.limit)
    log(f"{len(df):,} rows loaded")
    if args.holdout:
        df = hold_out(df, args.holdout, log)
    tr = df[df.split == "train"]
    feats = {"names": {}, "dropped": {}}
    full = None
    for t in tasks:
        if t == "presence":
            f = Featurizer(inputs=PRESENCE_ONLY).fit(tr)
            feats[t], feats["names"][t] = f.transform(df), f.names()
        else:
            if full is None:
                t0 = time.time()
                log(f"fitting features on {len(tr):,} train rows")
                f = Featurizer(text_features=args.text_features, min_df=args.min_df, blind=args.blind,
                               blind_ratio=args.blind_ratio, blind_floor=args.blind_floor).fit(tr)
                log(f"  fitted in {time.time() - t0:.0f}s: {len(f.numeric)} numeric, {len(f.categorical)} categorical columns, "
                    f"{0 if f.tok is None else len(f.tok.vocabulary_):,} tokens, {0 if f.tfidf is None else len(f.tfidf.vocabulary_):,} text terms")
                if args.blind:
                    log(f"  source-blind: {len(f.dropped):,} features dropped for saying more about the corpus than the intent; "
                        f"strongest " + ", ".join(f"{n} {v}" for n, v in f.dropped[:25]))
                full = (f.transform(df), f.names(), f.dropped)
                log(f"  matrix {full[0].shape[0]:,} x {full[0].shape[1]:,}, {full[0].nnz:,} non-zero, built in {time.time() - t0:.0f}s, {mem()}")
            feats[t], feats["names"][t], feats["dropped"][t] = full
    results = [train_one(t, df, feats, args, log) for t in tasks]
    print(report(results, len(df), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
