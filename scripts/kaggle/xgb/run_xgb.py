"""XGBoost baselines on a Kaggle GPU: rebuild mailrow from the dataset, then run each task in its own process.

Outputs go to /kaggle/working/xgb: <task>/metrics.json, preds.parquet, model.ubj, report.md per task, and
run_log.txt. A task that fails is logged and the rest still run.
"""
import glob
import json
import os
import subprocess
import sys
import time

DATA = os.path.dirname(next(iter(glob.glob("/kaggle/input/**/mailrow_src.json", recursive=True))))
WORK = "/kaggle/working"
OUT = os.path.join(WORK, "xgb")
os.makedirs(OUT, exist_ok=True)
code = json.load(open(os.path.join(DATA, "mailrow_src.json")))
os.makedirs("/tmp/src/mailrow", exist_ok=True)
for name, text in code.items():
    open(f"/tmp/src/mailrow/{name}", "w").write(text)
for p in glob.glob(os.path.join(DATA, "curated_*.parquet")):
    s = os.path.basename(p)[len("curated_"):-len(".parquet")]
    os.makedirs(f"/tmp/curated/rows/split={s}", exist_ok=True)
    dst = f"/tmp/curated/rows/split={s}/part-0.parquet"
    if not os.path.exists(dst):
        os.symlink(p, dst)
log = open(os.path.join(OUT, "run_log.txt"), "a")
env = {**os.environ, "PYTHONPATH": "/tmp/src", "PYTHONUNBUFFERED": "1"}
for task in ("intent", "bulk", "presence", "source"):
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} ===== {task} =====", flush=True)
    # stream the task's output line by line, so the Kaggle Logs tab shows it as it happens
    p = subprocess.Popen([sys.executable, "-u", "-m", "mailrow.baseline", "/tmp/curated", os.path.join(OUT, task),
                          "--tasks", task, "--device", "cuda"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        if "Warning" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    p.wait()
    msg = f"{time.strftime('%H:%M:%S')} {task}: exit {p.returncode} in {(time.time() - t0) / 60:.1f} min"
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()
