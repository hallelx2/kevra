"""Encoder baseline, run as a Kaggle GPU script (training-plan.md sections 8 and 10, step 6).

ModernBERT-base with two heads on the [CLS] vector: the ten intents (cross-entropy, square root inverse
frequency weights, the same as the XGBoost baseline) and bulk (binary). Text is what
scripts/kaggle/export_encoder.py wrote: subject, Clef's facts, body. Trained on train, the best epoch kept
by val loss, a temperature fitted on val per head, then every split scored with the shared metrics.py.

Speed (26 Nov 2026, after version 3 ran at 6 rows/s and stopped inside its first epoch):
- fp16 on GPUs without hardware bf16 (the T4), bf16 from compute 8.0.
- Optionally (ENC_CAP > 0), common intents capped at ENC_CAP training rows each, every row of the rarer ones kept. Each capped row is
  weighted up by (rows the intent has) / (rows kept), so the loss still sees the full training distribution and
  the intent weights match XGBoost's. Only the number of forward passes drops.
- Text is tokenised once at the start. Training batches are drawn from length buckets (shuffle, sort chunks of
  50 batches by length, shuffle the batches), and scoring runs in length order, so little time goes on padding.
- Every visible GPU is used (nn.DataParallel), and the micro-batch starts at the full batch, halving on
  out of GPU memory.
- A checkpoint is written every ENC_CKPT_MIN minutes. A run given an earlier run's output as input
  (ENC_RESUME=1) carries on from it, so the 12-hour session limit does not end training.

Writes to /kaggle/working: metrics.json, report.md, preds_<split>.parquet, train_log.txt (and ckpt.pt,
best.pt while running; both deleted at the end of a complete run unless ENC_KEEP_WEIGHTS=1).
Settings come from the environment so one script serves every run:
  ENC_MODEL (answerdotai/ModernBERT-base), ENC_MAXLEN (512), ENC_EPOCHS (2), ENC_BATCH (32), ENC_LR (3e-5),
  ENC_HOURS (11: the whole session; training stops early enough to leave time for scoring inside Kaggle's 12),
  ENC_LIMIT (rows per split, for tests), ENC_CAP (0: every training row; N keeps at most N rows per intent), ENC_SEED (0),
  ENC_MICRO (rows per forward pass, default the batch), ENC_EVAL_BATCH (128), ENC_LOG_EVERY (50 steps),
  ENC_PEEK_EVERY (1000 steps), ENC_CKPT_MIN (45), ENC_RESUME (0), ENC_KEEP_WEIGHTS (0).
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

try:  # ModernBERT needs transformers 4.48 or later; Kaggle's image may be older
    import transformers
    if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (4, 48):
        raise ImportError
except ImportError:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.48"], check=True)
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

DATA = next(iter(glob.glob("/kaggle/input/**/meta.json", recursive=True)), "data/meta.json")
DATA = os.path.dirname(DATA)
sys.path.insert(0, DATA)
import metrics  # noqa: E402  (the same file as mailrow/metrics.py, shipped with the dataset)

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
os.makedirs(OUT, exist_ok=True)
env = os.environ.get
MODEL = env("ENC_MODEL", "answerdotai/ModernBERT-base")
MAXLEN, EPOCHS = int(env("ENC_MAXLEN", 512)), int(env("ENC_EPOCHS", 2))
BATCH, LR = int(env("ENC_BATCH", 32)), float(env("ENC_LR", 3e-5))
HOURS, LIMIT = float(env("ENC_HOURS", 11)), int(env("ENC_LIMIT", 0))
CAP, SEED = int(env("ENC_CAP", 0)), int(env("ENC_SEED", 0))
EVAL_BATCH = int(env("ENC_EVAL_BATCH", 128))
micro = int(env("ENC_MICRO", BATCH))
LOG_EVERY, PEEK_EVERY = int(env("ENC_LOG_EVERY", 50)), int(env("ENC_PEEK_EVERY", 1000))
CKPT_MIN, RESUME, KEEP = float(env("ENC_CKPT_MIN", 45)), env("ENC_RESUME", "0") == "1", env("ENC_KEEP_WEIGHTS", "0") == "1"
HARMFUL = ("malware_delivery", "credential_phishing", "impersonation", "extortion", "advance_fee_fraud")
START = time.time()
torch.manual_seed(SEED)
np.random.seed(SEED)
logf = open(os.path.join(OUT, "train_log.txt"), "a")


def log(m):
    line = f"{time.strftime('%H:%M:%S')} {m}"
    print(line, flush=True)
    logf.write(line + "\n")
    logf.flush()


def counts_of(y):
    c = np.bincount(y, minlength=K)
    return {CLASSES[i]: int(c[i]) for i in np.nonzero(c)[0]}


# ---- data -----------------------------------------------------------------------------------------
meta = json.load(open(os.path.join(DATA, "meta.json")))
CLASSES = meta["classes"]
K = len(CLASSES)
splits = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(DATA, "*.parquet")))}
if LIMIT:
    splits = {s: d.sample(min(len(d), LIMIT), random_state=SEED) for s, d in splits.items()}
splits = {s: d.reset_index(drop=True) for s, d in splits.items()}
log(f"model {MODEL}, data {meta}")
for s, d in splits.items():
    log(f"  {s}: {len(d):,} rows, {int(d.is_gmail.sum()):,} Gmail, text chars median {int(d.text.str.len().median()):,}, "
        f"intents {counts_of(d.intent.to_numpy())}")

full_train = splits.pop("train")
n_full = np.bincount(full_train.intent, minlength=K).astype(float)
if CAP:
    rng0 = np.random.default_rng(SEED)
    keep = np.concatenate([rng0.permutation(np.flatnonzero(full_train.intent.to_numpy() == c))[:CAP] for c in range(K)])
    train = full_train.iloc[rng0.permutation(keep)].reset_index(drop=True)
else:
    train = full_train
n_kept = np.bincount(train.intent, minlength=K).astype(float)
undo_cap = np.where(n_kept > 0, n_full / np.maximum(n_kept, 1), 0.0)               # full / kept per intent
class_w = np.where(n_full > 0, np.sqrt(n_full.max() / np.maximum(n_full, 1)), 0.0)  # as XGBoost, on full counts
log(f"training rows {len(train):,} of {len(full_train):,} (cap {CAP or 'none'} per intent): {counts_of(train.intent.to_numpy())}")
log("per intent: class weight x full/kept = row weight: " + ", ".join(
    f"{c} {a:.2f}x{b:.2f}={a * b:.2f}" for c, a, b in zip(CLASSES, class_w, undo_cap) if n_full[CLASSES.index(c)]))
del full_train

# ---- device -----------------------------------------------------------------------------------------
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
NGPU = torch.cuda.device_count() if use_amp else 0
# bf16 only where the GPU does it in hardware (compute capability 8.0+, Ampere and later). torch reports bf16 as
# "supported" on a T4 (7.5) because it can emulate it, and the emulation ran this model at 6 rows/s (26 Nov 2026).
cap = torch.cuda.get_device_capability(0) if use_amp else (0, 0)
amp_dtype = torch.bfloat16 if use_amp and cap >= (8, 0) else torch.float16
if use_amp:
    for i in range(NGPU):
        g = torch.cuda.get_device_properties(i)
        log(f"GPU {i}: {g.name}, compute {g.major}.{g.minor}, {g.total_memory / 2**30:.1f} GB")
    log(f"{NGPU} GPU(s), autocast {amp_dtype}, torch {torch.__version__}, transformers {__import__('transformers').__version__}")
else:
    log("no GPU, running on CPU")
w_intent = torch.tensor(class_w * undo_cap, dtype=torch.float32, device=dev)   # intent loss: class weight and cap
w_bulk = torch.tensor(undo_cap, dtype=torch.float32, device=dev)               # bulk loss: the cap only

# ---- tokenise once ------------------------------------------------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL)
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
t0 = time.time()


def tokenise(df):
    ids = tok(df.text.tolist(), truncation=True, max_length=MAXLEN, padding=False)["input_ids"]
    return [np.asarray(x, dtype=np.int32) for x in ids]


train_ids = tokenise(train)
eval_ids = {s: tokenise(d) for s, d in splits.items()}
lens = np.array([len(x) for x in train_ids])
log(f"tokenised in {time.time() - t0:.0f} s: train tokens median {int(np.median(lens))}, "
    f"cut at {MAXLEN}: {(lens >= MAXLEN).mean():.1%}")


def collate(seqs):
    n, m = len(seqs), max(len(x) for x in seqs)
    ids = np.full((n, m), PAD, dtype=np.int64)
    mask = np.zeros((n, m), dtype=np.int64)
    for i, x in enumerate(seqs):
        ids[i, :len(x)], mask[i, :len(x)] = x, 1
    return torch.from_numpy(ids).to(dev, non_blocking=True), torch.from_numpy(mask).to(dev, non_blocking=True)


def epoch_batches(ep):
    """Batches for one epoch: a fresh shuffle, chunks of 50 batches sorted by length, batch order shuffled.
    Depends only on the seed and the epoch, so a resumed run rebuilds the same plan."""
    rng = np.random.default_rng(SEED * 1000 + ep)
    perm = rng.permutation(len(train_ids))
    chunk = BATCH * 50
    out = []
    for i in range(0, len(perm), chunk):
        c = perm[i:i + chunk]
        c = c[np.argsort(lens[c], kind="stable")]
        out += [c[j:j + BATCH] for j in range(0, len(c), BATCH)]
    order = rng.permutation(len(out))
    return [out[i] for i in order]


# ---- model ----------------------------------------------------------------------------------------------
def gpu_mem():
    if not use_amp:
        return ""
    return ", ".join(f"GPU{i} {torch.cuda.memory_allocated(i) / 2**30:.1f}/{torch.cuda.max_memory_allocated(i) / 2**30:.1f} GB"
                     for i in range(NGPU))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.intent = nn.Linear(h, K)
        self.bulk = nn.Linear(h, 1)

    def forward(self, ids, mask):
        x = self.drop(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
        return self.intent(x), self.bulk(x).squeeze(-1)


net = Net().to(dev)
model = nn.DataParallel(net) if NGPU > 1 else net   # net holds the weights; model is what runs them
log(f"{sum(p.numel() for p in net.parameters()) / 1e6:.0f}M parameters, {gpu_mem()}")
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
steps_per_epoch = math.ceil(len(train) / BATCH)
steps = EPOCHS * steps_per_epoch
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
# Weighted cross-entropy with reduction "mean" divides by the weights inside each micro-batch, so a rare row's
# pull depended on the micro-batch size (1.8x the full-batch loss at micro 8 on a test batch, 26 Nov 2026).
# Each loss is now a weighted sum divided by the whole step's weight, the same whatever the micro-batch.
ce, bce = nn.CrossEntropyLoss(weight=w_intent, reduction="sum"), nn.BCEWithLogitsLoss(reduction="none")
y_int = torch.tensor(train.intent.to_numpy(), device=dev)
y_bulk = torch.tensor(train.bulk.to_numpy(), dtype=torch.float32, device=dev)
log(f"{EPOCHS} epochs x {steps_per_epoch:,} steps of {BATCH} rows, micro-batch {micro}, max length {MAXLEN}, lr {LR}")
EVAL_RATE = None   # rows/s while scoring, measured by predict(); sets how much time to keep for scoring


@torch.no_grad()
def predict(ids_list, name=""):
    global EVAL_BATCH, EVAL_RATE
    model.eval()
    pi, pb, i, t0, nb = [], [], 0, time.time(), 0
    order = np.argsort([len(x) for x in ids_list], kind="stable")   # length order: little padding
    while i < len(order):
        try:
            ids, mask = collate([ids_list[k] for k in order[i:i + EVAL_BATCH]])
            with torch.autocast(dev, dtype=amp_dtype, enabled=use_amp):
                li, lb = model(ids, mask)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            EVAL_BATCH = max(1, EVAL_BATCH // 2)
            log(f"out of GPU memory while scoring, eval batch now {EVAL_BATCH}")
            continue
        pi.append(torch.softmax(li.float(), -1).cpu().numpy())
        pb.append(torch.sigmoid(lb.float()).cpu().numpy())
        i += EVAL_BATCH
        nb += 1
        if name and nb % 50 == 0:
            log(f"  scoring {name}: {min(i, len(order)):,}/{len(order):,} ({min(i, len(order)) / (time.time() - t0):.0f} rows/s)")
    EVAL_RATE = len(order) / max(time.time() - t0, 1e-9)
    model.train()
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return np.concatenate(pi)[back], np.concatenate(pb)[back]


def train_step(idx):
    """One optimiser step over BATCH rows, in micro-batches. Out of GPU memory halves the micro-batch and redoes the step."""
    global micro
    yi_all, yb_all = y_int[idx], y_bulk[idx]
    wi_sum, rb = w_intent[yi_all].sum(), w_bulk[yi_all]
    rb_sum = rb.sum()
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            total = 0.0
            for k in range(0, len(idx), micro):
                ids, mask = collate([train_ids[j] for j in idx[k:k + micro]])
                yi, yb = yi_all[k:k + micro], yb_all[k:k + micro]
                with torch.autocast(dev, dtype=amp_dtype, enabled=use_amp):
                    li, lb = model(ids, mask)
                loss = ce(li.float(), yi) / wi_sum + (bce(lb.float(), yb) * rb[k:k + micro]).sum() / rb_sum
                scaler.scale(loss).backward()
                total += loss.item()
            break
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if micro == 1:
                raise
            micro = max(1, micro // 2)
            log(f"out of GPU memory, micro-batch now {micro}, redoing the step")
    scaler.unscale_(opt)
    gnorm = nn.utils.clip_grad_norm_(net.parameters(), 1.0).item()
    scaler.step(opt)
    scaler.update()
    sched.step()
    return total, gnorm


# ---- checkpoints ------------------------------------------------------------------------------------------
CKPT, BEST = os.path.join(OUT, "ckpt.pt"), os.path.join(OUT, "best.pt")
SETTINGS = {"model": MODEL, "maxlen": MAXLEN, "batch": BATCH, "lr": LR, "cap": CAP, "seed": SEED, "epochs": EPOCHS,
            "limit": LIMIT, "train_rows": len(train)}


def save_ckpt(ep, step, done, best):
    t = time.time()
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "ep": ep, "step": step, "done": done, "micro": micro, "settings": SETTINGS,
                "best": None if best is None else {"vloss": best[0], "ep": best[1], "seen": best[2], "pv": best[3], "bv": best[4]}},
               CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)
    log(f"  checkpoint at epoch {ep + 1} step {step:,} ({time.time() - t:.0f} s)")


start_ep, start_step, done, best = 0, 0, 0, None
if RESUME:
    found = sorted(glob.glob("/kaggle/input/**/ckpt.pt", recursive=True)) or sorted(glob.glob("resume/**/ckpt.pt", recursive=True))
    if not found:
        raise SystemExit("ENC_RESUME=1 but no ckpt.pt among the inputs")
    c = torch.load(found[0], map_location=dev, weights_only=False)
    if c["settings"] != SETTINGS:
        raise SystemExit(f"checkpoint settings {c['settings']} differ from this run's {SETTINGS}")
    net.load_state_dict(c["net"])
    opt.load_state_dict(c["opt"])
    sched.load_state_dict(c["sched"])
    scaler.load_state_dict(c["scaler"])
    start_ep, start_step, done, micro = c["ep"], c["step"], c["done"], c["micro"]
    if c["best"]:
        b = c["best"]
        best = (b["vloss"], b["ep"], b["seen"], b["pv"], b["bv"])
        torch.save(torch.load(os.path.join(os.path.dirname(found[0]), "best.pt"), map_location="cpu"), BEST)
    log(f"resumed from {found[0]}: epoch {start_ep + 1}, step {start_step:,}, {done / steps_per_epoch:.2f} epochs done")

# ---- training ------------------------------------------------------------------------------------------------
peek_rows = np.random.default_rng(1).permutation(len(splits["val"]))[:2000]
peek_ids, peek_y = [eval_ids["val"][i] for i in peek_rows], splits["val"].intent.to_numpy()[peek_rows]
SCORE_ROWS = sum(len(d) for d in splits.values())   # one end-of-epoch val pass, then every other split (val is reused)


def time_left_for_scoring():
    """Seconds still needed after training: one val pass to pick the epoch, then every split. 1.3x for safety."""
    return 1.3 * SCORE_ROWS / (EVAL_RATE or 15.0)


predict(peek_ids)   # measure scoring speed now, so the time budget is right from the first step
log(f"scoring speed {EVAL_RATE:.0f} rows/s, {time_left_for_scoring() / 60:.0f} min kept for scoring")

out_of_time, last_ckpt = False, time.time()
for ep in range(start_ep, EPOCHS):
    t0, total, n = time.time(), 0.0, 0
    plan = epoch_batches(ep)
    first = start_step if ep == start_ep else 0
    for step in range(first, len(plan)):
        loss, gnorm = train_step(plan[step])
        total, n, done = total + loss, n + 1, done + 1
        if step % LOG_EVERY == 0:
            rate = n * BATCH / (time.time() - t0)
            left = (steps - done) * BATCH / max(rate, 1e-9)
            log(f"epoch {ep + 1}/{EPOCHS} step {step:,}/{steps_per_epoch:,} loss {total / n:.4f} (last {loss:.4f}) "
                f"grad {gnorm:.2f} lr {sched.get_last_lr()[0]:.2e} {rate:.0f} rows/s, about {left / 3600:.1f} h left, "
                f"micro {micro}, {gpu_mem()}")
        if step and step % PEEK_EVERY == 0:
            pp, _ = predict(peek_ids)
            log(f"  peek at {len(peek_ids):,} val rows: accuracy {(pp.argmax(1) == peek_y).mean():.4f}, "
                f"log loss {metrics.nll(peek_y, pp):.4f}")
        if time.time() - last_ckpt > CKPT_MIN * 60:
            save_ckpt(ep, step + 1, done, best)
            last_ckpt = time.time()
        if time.time() - START + time_left_for_scoring() > HOURS * 3600:
            log(f"time budget reached after {done / steps_per_epoch:.2f} epochs, stopping training "
                f"(keeping {time_left_for_scoring() / 60:.0f} min for scoring)")
            save_ckpt(ep, step + 1, done, best)   # a later run with ENC_RESUME=1 carries on from here
            out_of_time = True
            break
    pv, bv = predict(eval_ids["val"], "val")
    vloss = metrics.nll(splits["val"].intent.to_numpy(), pv)
    log(f"epoch {ep + 1} done in {(time.time() - t0) / 60:.0f} min, val intent log loss {vloss:.4f}, "
        f"val accuracy {(pv.argmax(1) == splits['val'].intent).mean():.4f}")
    if best is None or vloss < best[0]:
        best = (vloss, ep + 1, done / steps_per_epoch, pv, bv)   # keep its val predictions, no second val pass
        torch.save(net.state_dict(), BEST)
        log(f"  best so far, saved epoch {ep + 1} ({done / steps_per_epoch:.2f} epochs of training seen)")
    if out_of_time:
        save_ckpt(ep, step + 1, done, best)   # again, now holding this partial epoch's val result
        break
    if ep + 1 < EPOCHS:
        save_ckpt(ep + 1, 0, done, best)
        last_ckpt = time.time()

net.load_state_dict(torch.load(BEST, map_location=dev))
log(f"loading best epoch {best[1]}")
pv, bv = best[3], best[4]
t_int = metrics.temperature(splits["val"].intent.to_numpy(), pv)
bv2 = np.column_stack([1 - bv, bv])
t_bulk = metrics.temperature(splits["val"].bulk.to_numpy(), bv2)
res = {"model": MODEL, "best_epoch": best[1], "epochs_seen": best[2], "complete": not out_of_time, "seed": SEED,
       "cap": CAP, "train_rows": len(train), "gpus": NGPU, "maxlen": MAXLEN, "gmail": meta["gmail"],
       "temperature_intent": t_int, "temperature_bulk": t_bulk, "minutes": (time.time() - START) / 60, "intent": {}, "bulk": {}}
for s, d in splits.items():
    log(f"scoring {s} ({len(d):,} rows)")
    p, b = predict(eval_ids[s], s) if s != "val" else (pv, bv)
    pc = metrics.scale(p, t_int)
    bc = metrics.scale(np.column_stack([1 - b, b]), t_bulk)
    yi, yb = d.intent.to_numpy(), d.bulk.to_numpy()
    r = metrics.summary(yi, pc, CLASSES, HARMFUL)
    r["ece_raw"] = metrics.ece(yi, p)
    res["intent"][s] = r
    res["bulk"][s] = metrics.summary(yb, bc, ["not_bulk", "bulk"])
    log(f"  {s}: accuracy {r['accuracy']:.4f}, macro-F1 {r['macro_f1'] or 0:.3f}, harmful recall {r['harmful_recall'] or 0:.3f}, "
        f"ECE {r['ece']:.4f}, bulk accuracy {res['bulk'][s]['accuracy']:.4f}")
    if "is_gmail" in d and d.is_gmail.any() and (~d.is_gmail).any():
        g = d.is_gmail.to_numpy()
        res["intent"][s + ":gmail"] = metrics.summary(yi[g], pc[g], CLASSES, HARMFUL)
        res["intent"][s + ":public"] = metrics.summary(yi[~g], pc[~g], CLASSES, HARMFUL)
    pd.DataFrame({"row_id": d.row_id.to_numpy(), "y": yi, **{f"p_{c}": pc[:, i] for i, c in enumerate(CLASSES)},
                  "p_bulk": bc[:, 1]}).to_parquet(os.path.join(OUT, f"preds_{s}.parquet"), index=False)
json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=1, default=float)


def f(v, pct=False):
    return "–" if v is None else (f"{v:.1%}" if pct else f"{v:.3f}")


md = [f"# Encoder baseline: {MODEL}\n", ("" if not out_of_time else
      f"**Incomplete run: the time budget stopped training after {best[2]:.2f} of {EPOCHS} epochs. "
      f"ckpt.pt and best.pt are kept for a run with ENC_RESUME=1.**\n\n") +
      f"Best epoch {best[1]} ({best[2]:.2f} epochs of training seen), {len(train):,} training rows "
      f"(cap {CAP or 'none'} per intent), max length {MAXLEN}, {NGPU} GPU(s), {res['minutes']:.0f} min, Gmail {meta['gmail']}d. "
      f"Temperatures: intent {t_int:.2f}, bulk {t_bulk:.2f}. Scores are agreement with Clef's confident labels.\n",
      "| split | n | accuracy | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier | bulk accuracy |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for s, m in res["intent"].items():
    bk = res["bulk"].get(s, {})
    md.append(f"| {s} | {m['n']:,} | {f(m['accuracy'], 1)} | {f(m['macro_f1'])} | {f(m['harmful_recall'], 1)} | "
              f"{f(m['harmless_called_harmful'], 1)} | {f(m['ece'])} | {f(m.get('ece_raw'))} | {f(m['brier'])} | {f(bk.get('accuracy'), 1)} |")
names = [s for s in res["intent"] if ":" not in s]
md += ["\nPer intent, recall / precision (support):\n", "| intent | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
for c in CLASSES:
    cells = []
    for s in names:
        pc = res["intent"][s]["per_class"][c]
        cells.append(f"{f(pc['recall'], 1)} / {f(pc['precision'], 1)} ({pc['support']:,})" if pc["support"] else "–")
    md.append(f"| {c} | " + " | ".join(cells) + " |")
open(os.path.join(OUT, "report.md"), "w").write("\n".join(md) + "\n")
if not out_of_time and not KEEP:
    for p in (CKPT, BEST):
        if os.path.exists(p):
            os.remove(p)
log("done")
print("\n".join(md))
