"""XGBoost held out by source, with and without source-blind inputs, on a Kaggle GPU.

Answers whether XGBoost reads the email or recognises the corpus. Each run holds a corpus family out of
train and val (mailrow.baseline --holdout) and scores its rows as held_val and held_train:
  std_<family>    the inputs the published baseline used
  blind_<family>  source-blind inputs (mailrow/features.py, "Source-blind mode")
plus source_blind (can the blind inputs still name the corpus? the standard inputs did 98.6% of the time)
and intent_blind (the blind baseline on the usual splits, nothing held out).

The mailrow package travels inside this file (CODE, filled in by build.py), so the curated dataset needn't
be re-uploaded when the code changes. Outputs: /kaggle/working/xgb_holdout/<run>/<task>/..., run_log.txt.
A run that fails is logged and the rest still run.
"""
import glob
import json
import os
import subprocess
import sys
import time

CODE = {}   # file name -> source, filled in by build.py
RUNS = [
    ("std_ceas08", ["--tasks", "intent", "--holdout", "ceas08"]),
    ("blind_ceas08", ["--tasks", "intent", "--holdout", "ceas08", "--blind"]),
    ("source_blind", ["--tasks", "source", "--blind"]),
    ("std_enron", ["--tasks", "intent", "--holdout", "enron"]),
    ("blind_enron", ["--tasks", "intent", "--holdout", "enron", "--blind"]),
    ("std_trec07", ["--tasks", "intent", "--holdout", "trec07"]),
    ("blind_trec07", ["--tasks", "intent", "--holdout", "trec07", "--blind"]),
    ("intent_blind", ["--tasks", "intent", "--blind"]),
]

DATA = os.path.dirname(next(iter(glob.glob("/kaggle/input/**/curated_train.parquet", recursive=True))))
OUT = "/kaggle/working/xgb_holdout"
os.makedirs(OUT, exist_ok=True)
if not CODE:
    raise SystemExit("CODE is empty: push the copy build.py writes, not this template")
os.makedirs("/tmp/src/mailrow", exist_ok=True)
for name, text in CODE.items():
    open(f"/tmp/src/mailrow/{name}", "w").write(text)
for p in glob.glob(os.path.join(DATA, "curated_*.parquet")):
    s = os.path.basename(p)[len("curated_"):-len(".parquet")]
    os.makedirs(f"/tmp/curated/rows/split={s}", exist_ok=True)
    dst = f"/tmp/curated/rows/split={s}/part-0.parquet"
    if not os.path.exists(dst):
        os.symlink(p, dst)
log = open(os.path.join(OUT, "run_log.txt"), "a")
env = {**os.environ, "PYTHONPATH": "/tmp/src", "PYTHONUNBUFFERED": "1"}
only = [r for r in os.environ.get("XGB_RUNS", "").split(",") if r]
for name, args in RUNS:
    if only and name not in only:
        continue
    if os.path.exists(os.path.join(OUT, name, "report.md")):
        print(f"{name}: already done, skipped", flush=True)
        continue
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} ===== {name} =====", flush=True)
    p = subprocess.Popen([sys.executable, "-u", "-m", "mailrow.baseline", "/tmp/curated", os.path.join(OUT, name),
                          "--device", "cuda", *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        if "Warning" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
        log.write(f"[{name}] {line}")
        log.flush()
    p.wait()
    msg = f"{time.strftime('%H:%M:%S')} {name}: exit {p.returncode} in {(time.time() - t0) / 60:.1f} min"
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()
