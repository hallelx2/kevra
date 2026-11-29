"""Kevra stage 1, run as a Kaggle GPU script (training-plan.md sections 3, 6 and 10, step 7).

Kevra is a System One model: Qwen3.5-0.8B fine-tuned to answer fixed questions about an email in one forward
pass, without generating text. Each answer is read where its slot sits in the prompt: the hidden state there is
multiplied by the (frozen, tied) embedding rows of that question's option tokens only, and a softmax over those
rows is the answer. No 248k-token vocabulary projection is ever computed.

Prompt (pieces from scripts/kaggle/export_kevra.py):
    Email / From (hashed) / Subject / Facts / Recipient history / Body (cut to KEVRA_BODY_TOKENS)
    What kind of email is this? A malware delivery ... J personal or work.
    Intent:[slot 1] -
    Is it bulk mail, sent to many people at once? Bulk:[slot 2]
Right padding only. Every layer is causal, so padding after a row's last token never reaches its slots, and no
attention mask is passed.

Questions trained now: intent (ten options) and bulk (yes / no). Interest and the action need labels this
project hasn't built yet (training-plan.md 4.5 and 6), and join in a later run.

Loss (training-plan.md 6, stage 1):
- intent: cross-entropy against Clef's probabilities (soft targets, "unclear" removed and renormalised);
  rule-labelled rows are one-hot. Each row weighted by its intent's square root inverse frequency, the same
  weights as both baselines. A weighted sum divided by the whole step's weight, so the micro-batch size never
  changes a row's pull.
- bulk: binary cross-entropy against Clef's bulk probability.
- Feature dropout: in training, the facts and the history are each replaced by "not available" with
  probability KEVRA_DROP, so the model learns to decide when a group is missing (training-plan.md 3).

Precision. A T4 has no hardware bf16, and Qwen3.5 was trained in bf16, so a forward pass in fp16 can overflow.
Weights stay fp32 and the forward pass runs under fp16 autocast. Every step checks its answers for non-finite
values; a step with any is skipped and counted, and the run stops if more than KEVRA_MAX_BAD of steps are bad,
rather than train on garbage. The embedding matrix (254M of the 0.8B) is frozen: answers only read 12 of its rows.

Memory and speed: gradient checkpointing, 8-bit AdamW (bitsandbytes) by default, every visible GPU through
DistributedDataParallel (one process per GPU), batches drawn from length buckets, checkpoints every
KEVRA_CKPT_MIN minutes and KEVRA_RESUME=1 to carry on in a new session, as the encoder baseline does.

Latency (the author's priority, 26 Nov 2026): after scoring, the trained model is timed on single emails, one
at a time, on the GPU and on the CPU, at body budgets KEVRA_BENCH_BUDGETS; and val is rescored at each budget
so the speed of every budget sits next to what it costs in accuracy.

Writes to /kaggle/working: metrics.json, report.md, preds_<split>.parquet, latency.json, train_log.txt, and
kevra_stage1.pt (the trained decoder in fp16) unless KEVRA_KEEP_WEIGHTS=0. ckpt.pt and best.pt while running.

Settings come from RUN below (rewritten by the push step) or the environment:
  KEVRA_MODEL (Qwen/Qwen3.5-0.8B), KEVRA_BODY_TOKENS (512), KEVRA_EPOCHS (1), KEVRA_BATCH (32, all GPUs together),
  KEVRA_MICRO (4 rows per forward pass per GPU), KEVRA_LR (1e-5), KEVRA_OPTIM (adamw8bit | adamw), KEVRA_DROP (0.1),
  KEVRA_HOURS (11), KEVRA_LIMIT (rows per split, for probes), KEVRA_CAP (0: every training row; N keeps at most N
  rows per intent, each weighted up by full / kept so the loss still sees the full distribution), KEVRA_SEED (0), KEVRA_EVAL_BATCH (16),
  KEVRA_LOG_EVERY (20), KEVRA_PEEK_EVERY (500), KEVRA_CKPT_MIN (45), KEVRA_RESUME (0), KEVRA_KEEP_WEIGHTS (1),
  KEVRA_FLA (1: try the flash-linear-attention kernels, kept only if they run here), KEVRA_MAX_BAD (0.01),
  KEVRA_BENCH_BUDGETS (128,256,512,1024), KEVRA_BENCH_GPU (100 emails), KEVRA_BENCH_CPU (20 emails),
  KEVRA_BUDGET_ROWS (3000 val rows rescored per budget),
  KEVRA_HOLDOUT (none: comma-separated corpus families, e.g. ceas08, left out of training; see below).

Held out by source (training-plan.md section 5). With KEVRA_HOLDOUT set, every train and val row whose
near-duplicate cluster touches a held-out family (the export's families column) is taken out of both and scored
as its own split, "held". So no near-copy of a held-out email is trained on, and val stays free of the family too.
The report splits "held" into the rows that came from val (the rows a run with the family in training also
scored, for a like-for-like comparison) and the rows that came from train.
"""
RUN = {}   # the push step writes this run's settings here, e.g. {"KEVRA_LIMIT": "4000"}

import glob
import json
import math
import os
import subprocess
import sys
import time

for k, v in RUN.items():
    os.environ.setdefault(k, str(v))
env = os.environ.get


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


FLA_NOTE = "not tried"
if __name__ == "__main__" and env("KEVRA_CHILD") is None:
    # Set up once, in the parent, before any process imports transformers.
    import transformers
    if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 0):
        pip("-U", "transformers>=5")
    if env("KEVRA_OPTIM", "adamw8bit") == "adamw8bit":
        pip("bitsandbytes")
    if env("KEVRA_FLA", "1") == "1":
        # Qwen3.5's linear-attention layers use these Triton kernels when installed, and a slow pure-torch path
        # when not. Triton on a T4 (compute 7.5) is not a given, so the kernels are run once on random fp16 input
        # in a separate process; if that fails or gives non-finite output, they are uninstalled.
        try:
            pip("flash-linear-attention")
            test = ("import torch;from fla.ops.gated_delta_rule import chunk_gated_delta_rule as f;"
                    "B,T,H,D=2,300,4,128;d='cuda';h=torch.float16;"
                    "q=torch.nn.functional.normalize(torch.randn(B,T,H,D,device=d),dim=-1).to(h).requires_grad_();"
                    "k=torch.nn.functional.normalize(torch.randn(B,T,H,D,device=d),dim=-1).to(h).requires_grad_();"
                    "v=torch.randn(B,T,H,D,device=d,dtype=h,requires_grad=True);"
                    "g=(-torch.rand(B,T,H,device=d)).requires_grad_();b=torch.rand(B,T,H,device=d,dtype=h).requires_grad_();"
                    "o,_=f(q,k,v,g,b);o.float().sum().backward();"
                    "assert torch.isfinite(o).all() and torch.isfinite(q.grad).all();print('ok')")
            r = subprocess.run([sys.executable, "-c", test], capture_output=True, text=True, timeout=600)
            if r.returncode == 0 and "ok" in r.stdout:
                FLA_NOTE = "flash-linear-attention kernels in use"
            else:
                subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "flash-linear-attention", "fla-core"])
                FLA_NOTE = "flash-linear-attention failed its test here, pure-torch path in use: " + (r.stderr or r.stdout)[-300:]
        except Exception as e:   # the install itself failed
            FLA_NOTE = f"flash-linear-attention not installable ({e}), pure-torch path in use"
    os.environ["KEVRA_FLA_NOTE"] = FLA_NOTE

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

DATA = os.path.dirname(next(iter(glob.glob("/kaggle/input/**/meta.json", recursive=True)), "data/meta.json"))
sys.path.insert(0, DATA)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
os.makedirs(OUT, exist_ok=True)

MODEL = env("KEVRA_MODEL", "Qwen/Qwen3.5-0.8B")
BODY_TOK, EPOCHS = int(env("KEVRA_BODY_TOKENS", 512)), int(env("KEVRA_EPOCHS", 1))
BATCH, MICRO, LR = int(env("KEVRA_BATCH", 32)), int(env("KEVRA_MICRO", 4)), float(env("KEVRA_LR", 1e-5))
OPTIM, DROP = env("KEVRA_OPTIM", "adamw8bit"), float(env("KEVRA_DROP", 0.1))
HOURS, LIMIT, SEED = float(env("KEVRA_HOURS", 11)), int(env("KEVRA_LIMIT", 0)), int(env("KEVRA_SEED", 0))
CAP = int(env("KEVRA_CAP", 0))
HOLDOUT = sorted(f for f in env("KEVRA_HOLDOUT", "").split(",") if f)
EVAL_BATCH = int(env("KEVRA_EVAL_BATCH", 16))
LOG_EVERY, PEEK_EVERY = int(env("KEVRA_LOG_EVERY", 20)), int(env("KEVRA_PEEK_EVERY", 500))
CKPT_MIN, RESUME = float(env("KEVRA_CKPT_MIN", 45)), env("KEVRA_RESUME", "0") == "1"
KEEP, MAX_BAD = env("KEVRA_KEEP_WEIGHTS", "1") == "1", float(env("KEVRA_MAX_BAD", 0.01))
BUDGETS = [int(x) for x in env("KEVRA_BENCH_BUDGETS", "128,256,512,1024").split(",")]
BENCH_GPU, BENCH_CPU = int(env("KEVRA_BENCH_GPU", 100)), int(env("KEVRA_BENCH_CPU", 20))
BUDGET_ROWS = int(env("KEVRA_BUDGET_ROWS", 3000))
HARMFUL = ("malware_delivery", "credential_phishing", "impersonation", "extortion", "advance_fee_fraud")
MAX_BODY = max([BODY_TOK] + BUDGETS)

PRE = "Email\n"
BODY_LABEL = "Body:\n"
TAIL = ("\n\nWhat kind of email is this? A malware delivery, B credential phishing, C impersonation, D extortion, "
        "E advance-fee fraud, F transactional, G marketing, H bulk unsolicited, I cold outreach, J personal or work.\n"
        "Intent:")
MID = " -\nIs it bulk mail, sent to many people at once? Bulk:"
INTENT_OPTS = [" A", " B", " C", " D", " E", " F", " G", " H", " I", " J"]
BULK_OPTS = [" no", " yes"]
FACTS_NA, HIST_NA = "Facts: not available\n", "Recipient history: not available\n"


# ---- one process per GPU ------------------------------------------------------------------------------
def run(rank, world):
    import metrics  # noqa: E402  (the same file as mailrow/metrics.py, shipped with the dataset)
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    ddp = world > 1
    if ddp:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29512")
        dist.init_process_group("nccl", rank=rank, world_size=world)
    main = rank == 0
    dev = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if dev != "cpu":
        torch.cuda.set_device(rank)
    use_amp = dev != "cpu"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.get_device_capability(rank) >= (8, 0) else torch.float16
    START = time.time()
    torch.manual_seed(SEED + rank)
    logf = open(os.path.join(OUT, "train_log.txt"), "a") if main else None

    def log(m):
        if main:
            line = f"{time.strftime('%H:%M:%S')} {m}"
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()

    def barrier():
        if ddp:
            dist.barrier()

    def agree(flag):
        """Rank 0's decision, everywhere."""
        if not ddp:
            return flag
        t = torch.tensor([1 if flag else 0], device=dev)
        dist.broadcast(t, 0)
        return bool(t.item())

    # ---- data ----------------------------------------------------------------------------------------
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    CLASSES = meta["classes"]
    K = len(CLASSES)
    splits = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(DATA, "*.parquet")))}
    if HOLDOUT:
        if "families" not in splits["train"].columns:
            raise SystemExit("KEVRA_HOLDOUT is set but the data has no families column; re-export with export_kevra.py")
        known = set(",".join(pd.concat([d.families for d in splits.values()])).split(",")) - {""}
        if set(HOLDOUT) - known:
            raise SystemExit(f"KEVRA_HOLDOUT names families not in the data: {sorted(set(HOLDOUT) - known)}; known: {sorted(known)}")
        held = []
        for s_ in ("train", "val"):
            d = splits[s_]
            m = d.families.fillna("").str.split(",").map(lambda f: bool(set(f) & set(HOLDOUT))).to_numpy()
            held.append(d[m].assign(from_split=s_))
            splits[s_] = d[~m]
        splits["held"] = pd.concat(held, ignore_index=True)
    if LIMIT:
        splits = {s: d.sample(min(len(d), LIMIT), random_state=SEED) for s, d in splits.items()}
    splits = {s: d.reset_index(drop=True) for s, d in splits.items()}
    log(f"model {MODEL}, data {meta}, {env('KEVRA_FLA_NOTE', 'not tried')}")
    if HOLDOUT:
        log(f"held out by source: {', '.join(HOLDOUT)}; every cluster touching it is out of train and val, scored as 'held'")
    for s, d in splits.items():
        c = np.bincount(d.intent, minlength=K)
        log(f"  {s}: {len(d):,} rows, {int(d.is_gmail.sum()):,} Gmail, {int((d.label_source != 'clef').sum()):,} rule-labelled, "
            f"intents {({CLASSES[i]: int(c[i]) for i in np.nonzero(c)[0]})}")
    train = splits.pop("train")
    n_full = np.bincount(train.intent, minlength=K).astype(float)
    class_w = np.where(n_full > 0, np.sqrt(n_full.max() / np.maximum(n_full, 1)), 0.0)
    if CAP:   # keep at most CAP rows of each intent, and weight each kept row up by full / kept, as the encoder's cap did
        rng0 = np.random.default_rng(SEED)
        keep = np.concatenate([rng0.permutation(np.flatnonzero(train.intent.to_numpy() == c))[:CAP] for c in range(K)])
        train = train.iloc[rng0.permutation(keep)].reset_index(drop=True)
    n_kept = np.bincount(train.intent, minlength=K).astype(float)
    undo_cap = np.where(n_kept > 0, n_full / np.maximum(n_kept, 1), 0.0)
    log(f"training rows {len(train):,} of {int(n_full.sum()):,} (cap {CAP or 'none'} per intent); row weight per intent: " +
        ", ".join(f"{c} {class_w[i]:.2f}x{undo_cap[i]:.2f}" for i, c in enumerate(CLASSES) if n_full[i]))

    # ---- tokens ----------------------------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(MODEL)

    def ids(texts):
        return [np.asarray(x, dtype=np.int32) for x in tok(list(texts), add_special_tokens=False)["input_ids"]]

    def one(t):
        return np.asarray(tok(t, add_special_tokens=False)["input_ids"], dtype=np.int32)

    def single(opts):
        out = []
        for o in opts:
            x = tok(o, add_special_tokens=False)["input_ids"]
            if len(x) != 1:
                raise SystemExit(f"option {o!r} is {len(x)} tokens with this tokenizer, it must be one")
            out.append(x[0])
        return out

    T_PRE, T_BODY, T_TAIL, T_MID = one(PRE), one(BODY_LABEL), one(TAIL), one(MID)
    T_FNA, T_HNA = one(FACTS_NA), one(HIST_NA)
    OPT_I, OPT_B = single(INTENT_OPTS), single(BULK_OPTS)
    PAD = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    t0 = time.time()

    def tokenise(d):
        return {"head": ids(d["head"]), "facts": ids(d["facts"]), "hist": ids(d["history"]),
                "body": [x[:MAX_BODY] for x in ids(d["body"].str.slice(0, MAX_BODY * 8))],
                "hist_na": (d["history"] == HIST_NA).to_numpy()}

    tr = tokenise(train)
    ev = {s: tokenise(d) for s, d in splits.items()}

    def build(t, i, budget, drop_rng=None):
        facts, hist = t["facts"][i], t["hist"][i]
        if drop_rng is not None:
            if drop_rng.random() < DROP:
                facts = T_FNA
            if not t["hist_na"][i] and drop_rng.random() < DROP:
                hist = T_HNA
        a = np.concatenate([T_PRE, t["head"][i], facts, hist, T_BODY, t["body"][i][:budget], T_TAIL])
        return np.concatenate([a, T_MID]), len(a) - 1, len(a) + len(T_MID) - 1

    lens = np.array([len(build(tr, i, BODY_TOK)[0]) for i in range(len(train))])
    blen = np.array([len(x) for x in tr["body"]])
    log(f"tokenised in {time.time() - t0:.0f} s: prompt tokens at body budget {BODY_TOK}: median {int(np.median(lens))}, "
        f"p95 {int(np.percentile(lens, 95))}, max {lens.max()}; body cut at {BODY_TOK}: {(blen > BODY_TOK).mean():.1%} of rows")

    def collate(seqs):
        m = max(len(x[0]) for x in seqs)
        a = np.full((len(seqs), m), PAD, dtype=np.int64)
        for i, (x, _, _) in enumerate(seqs):
            a[i, :len(x)] = x
        s1 = torch.tensor([x[1] for x in seqs], device=dev)
        s2 = torch.tensor([x[2] for x in seqs], device=dev)
        return torch.from_numpy(a).to(dev, non_blocking=True), s1, s2

    # ---- model -----------------------------------------------------------------------------------------
    class Kevra(nn.Module):
        def __init__(self):
            super().__init__()
            full = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
            full.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.dec = full.get_decoder()   # the text decoder; a vision tower, if the checkpoint has one, is dropped with `full`
            del full
            emb = self.dec.get_input_embeddings()
            emb.weight.requires_grad_(False)
            self.register_buffer("oi", torch.tensor(OPT_I), persistent=False)
            self.register_buffer("ob", torch.tensor(OPT_B), persistent=False)

        def forward(self, x, s1, s2):
            h = self.dec(input_ids=x, use_cache=False).last_hidden_state
            r = torch.arange(x.shape[0], device=x.device)
            w = self.dec.get_input_embeddings().weight
            li = h[r, s1] @ w[self.oi].T
            lb = h[r, s2] @ w[self.ob].T
            return li.float(), lb.float()

    net = Kevra().to(dev)
    ckpt_mods = [m for m in net.modules() if getattr(m, "gradient_checkpointing", False)]
    extra = [n for n, _ in net.named_parameters() if "mtp" in n or "visual" in n]
    log(f"gradient checkpointing on in {len(ckpt_mods)} module(s); parameters outside the text decoder: {extra[:5] or 'none'}")
    n_all = sum(p.numel() for p in net.parameters())
    params = [p for p in net.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    model = nn.parallel.DistributedDataParallel(net, device_ids=[rank])   # the probe found no parameters outside the decoder if ddp else net
    if main and use_amp:
        g = torch.cuda.get_device_properties(rank)
        log(f"{world} x {g.name}, compute {g.major}.{g.minor}, {g.total_memory / 2**30:.1f} GB, autocast {amp_dtype}, "
            f"torch {torch.__version__}, transformers {__import__('transformers').__version__}")
    log(f"{n_all / 1e6:.0f}M parameters in the decoder, {n_train / 1e6:.0f}M trained (embeddings frozen)")
    if OPTIM == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=LR, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / BATCH)
    steps = EPOCHS * steps_per_epoch
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * steps)), steps)
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    w_cls = torch.tensor(class_w * undo_cap, dtype=torch.float32, device=dev)   # intent loss: class weight and cap
    w_cap = torch.tensor(undo_cap, dtype=torch.float32, device=dev)             # bulk loss: the cap only
    T_int = torch.tensor(np.stack(train.t_intent.to_numpy()), dtype=torch.float32, device=dev)
    y_int = torch.tensor(train.intent.to_numpy(), device=dev)
    y_bulk = torch.tensor(train.bulk_p.to_numpy(), dtype=torch.float32, device=dev)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    log(f"{EPOCHS} epoch(s) x {steps_per_epoch:,} steps of {BATCH} rows ({BATCH // world} per GPU), micro {MICRO}, "
        f"body budget {BODY_TOK}, lr {LR}, optimiser {OPTIM}, feature dropout {DROP}")

    def gpu_mem():
        if not use_amp:
            return ""
        return f"GPU {torch.cuda.memory_allocated(rank) / 2**30:.1f}/{torch.cuda.max_memory_allocated(rank) / 2**30:.1f} GB"

    @torch.no_grad()
    def predict(t, idx_rows, budget=BODY_TOK, name=""):
        """Scores rows idx_rows of tokenised split t; every rank takes a share, rank 0 gets the whole."""
        model.eval()
        order = np.asarray(idx_rows)[np.argsort([len(t["body"][i][:budget]) + len(t["head"][i]) for i in idx_rows], kind="stable")]
        mine = order[rank::world]
        pi, pb, t0, nb = [], [], time.time(), 0
        for k in range(0, len(mine), EVAL_BATCH):
            x, s1, s2 = collate([build(t, i, budget) for i in mine[k:k + EVAL_BATCH]])
            with torch.autocast("cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                li, lb = net(x, s1, s2)
            pi.append(torch.softmax(li, -1).cpu().numpy())
            pb.append(torch.softmax(lb, -1)[:, 1].cpu().numpy())
            nb += 1
            if name and nb % 100 == 0:
                log(f"  scoring {name}: {min(k + EVAL_BATCH, len(mine)) * world:,}/{len(order):,} "
                    f"({min(k + EVAL_BATCH, len(mine)) * world / (time.time() - t0):.0f} rows/s)")
        pi = np.concatenate(pi) if pi else np.zeros((0, K))
        pb = np.concatenate(pb) if pb else np.zeros(0)
        if ddp:
            got = [None] * world
            dist.all_gather_object(got, (mine, pi, pb))
            mine = np.concatenate([g[0] for g in got])
            pi = np.concatenate([g[1] for g in got])
            pb = np.concatenate([g[2] for g in got])
        model.train()
        pos = {r: j for j, r in enumerate(mine)}
        sel = np.array([pos[r] for r in idx_rows])
        return pi[sel], pb[sel], len(order) / max(time.time() - t0, 1e-9)

    bad_steps = 0

    def train_step(idx, step_rng):
        nonlocal bad_steps
        wi_sum, wb_sum = w_cls[y_int[idx]].sum(), w_cap[y_int[idx]].sum()
        local = idx[rank::world]
        opt.zero_grad(set_to_none=True)
        total, finite = 0.0, True
        chunks = [local[k:k + MICRO] for k in range(0, len(local), MICRO)]
        for c, part in enumerate(chunks):
            x, s1, s2 = collate([build(tr, i, BODY_TOK, step_rng) for i in part])
            ctx = model.no_sync() if ddp and c < len(chunks) - 1 else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    li, lb = model(x, s1, s2)
                finite = finite and bool(torch.isfinite(li).all() and torch.isfinite(lb).all())
                pt = torch.as_tensor(part, device=dev)
                l_int = -(T_int[pt] * torch.log_softmax(li, -1)).sum(1)
                lb1 = lb[:, 1] - lb[:, 0]   # logit of yes over no
                loss = (l_int * w_cls[y_int[pt]]).sum() / wi_sum + (bce(lb1, y_bulk[pt]) * w_cap[y_int[pt]]).sum() / wb_sum
                loss = loss * world   # DDP averages gradients over ranks; each rank's loss is already its share of the step
                scaler.scale(loss).backward()
                total += loss.item() / world
        if ddp:
            f = torch.tensor([1.0 if finite else 0.0], device=dev)
            dist.all_reduce(f, op=dist.ReduceOp.MIN)
            finite = bool(f.item())
        if not finite:
            bad_steps += 1
            opt.zero_grad(set_to_none=True)
            scaler.update(scaler.get_scale() / 2) if scaler.is_enabled() else None
            sched.step()
            return float("nan"), float("nan")
        scaler.unscale_(opt)
        gnorm = nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt)
        scaler.update()
        sched.step()
        return total, gnorm

    # ---- checkpoints -----------------------------------------------------------------------------------
    CKPT, BEST = os.path.join(OUT, "ckpt.pt"), os.path.join(OUT, "best.pt")
    SETTINGS = {"model": MODEL, "body": BODY_TOK, "batch": BATCH, "lr": LR, "seed": SEED, "epochs": EPOCHS, "limit": LIMIT,
                "optim": OPTIM, "drop": DROP, "cap": CAP, "train_rows": len(train), "world": world, "holdout": HOLDOUT}

    def trainable_state():
        return {k: v for k, v in net.state_dict().items() if not k.endswith("embed_tokens.weight")}

    def save_ckpt(ep, step, done, best):
        if main:
            t = time.time()
            torch.save({"net": trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "ep": ep, "step": step, "done": done, "bad": bad_steps,
                        "settings": SETTINGS, "best": best}, CKPT + ".tmp")
            os.replace(CKPT + ".tmp", CKPT)
            log(f"  checkpoint at epoch {ep + 1} step {step:,} ({time.time() - t:.0f} s)")
        barrier()

    start_ep, start_step, done, best = 0, 0, 0, None
    if RESUME:
        found = sorted(glob.glob("/kaggle/input/**/ckpt.pt", recursive=True))
        if not found:
            raise SystemExit("KEVRA_RESUME=1 but no ckpt.pt among the inputs")
        c = torch.load(found[0], map_location=dev, weights_only=False)
        if c["settings"] != SETTINGS:
            raise SystemExit(f"checkpoint settings {c['settings']} differ from this run's {SETTINGS}")
        net.load_state_dict(c["net"], strict=False)
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        start_ep, start_step, done, best, bad_steps = c["ep"], c["step"], c["done"], c["best"], c["bad"]
        if best and main:
            torch.save(torch.load(os.path.join(os.path.dirname(found[0]), "best.pt"), map_location="cpu"), BEST)
        log(f"resumed from {found[0]}: epoch {start_ep + 1}, step {start_step:,}")

    # ---- training ---------------------------------------------------------------------------------------
    val = splits["val"]
    peek = np.random.default_rng(1).permutation(len(val))[:1000]
    score_rows = sum(len(d) for d in splits.values()) + len(BUDGETS) * min(BUDGET_ROWS, len(val))
    # The first passes compile the Triton kernels; timing them put scoring at 1.5 rows/s instead of about 12 and
    # stopped the first probe after one step (26 Nov 2026). So warm up first, then time.
    predict(ev["val"], peek[:4 * EVAL_BATCH * world])
    _, _, eval_rate = predict(ev["val"], peek[200:400])
    bench_s = 900   # latency bench, GPU and CPU, about 15 minutes at the defaults

    def time_left_for_scoring():
        return 1.3 * score_rows / max(eval_rate, 1e-9) + bench_s

    log(f"scoring speed {eval_rate:.1f} rows/s, {time_left_for_scoring() / 60:.0f} min kept for scoring and the latency bench")

    def epoch_batches(ep):
        rng = np.random.default_rng(SEED * 1000 + ep)
        perm = rng.permutation(len(train))
        chunk, out = BATCH * 50, []
        for i in range(0, len(perm), chunk):
            c = perm[i:i + chunk]
            c = c[np.argsort(lens[c], kind="stable")]
            out += [c[j:j + BATCH] for j in range(0, len(c), BATCH)]
        return [out[i] for i in rng.permutation(len(out))]

    out_of_time, last_ckpt, step = False, time.time(), 0
    for ep in range(start_ep, EPOCHS):
        t0, total, n, rows = time.time(), 0.0, 0, 0
        plan = epoch_batches(ep)
        first = start_step if ep == start_ep else 0
        for step in range(first, len(plan)):
            loss, gnorm = train_step(plan[step], np.random.default_rng((SEED, ep, step, rank)))
            done, rows = done + 1, rows + len(plan[step])
            if loss == loss:
                total, n = total + loss, n + 1
            if done > 50 and bad_steps / done > MAX_BAD:
                log(f"stopping: {bad_steps} of {done} steps had non-finite answers in {amp_dtype}, over the {MAX_BAD:.0%} allowed")
                raise SystemExit("fp16 overflow")
            if step % LOG_EVERY == 0:
                rate = rows / (time.time() - t0)
                log(f"epoch {ep + 1}/{EPOCHS} step {step:,}/{steps_per_epoch:,} loss {total / max(n, 1):.4f} (last {loss:.4f}) "
                    f"grad {gnorm:.2f} lr {sched.get_last_lr()[0]:.2e} {rate:.1f} rows/s, about "
                    f"{(steps - done) * BATCH / max(rate, 1e-9) / 3600:.1f} h left, bad steps {bad_steps}, {gpu_mem()}")
            if step and step % PEEK_EVERY == 0:
                pp, _, _ = predict(ev["val"], peek)
                yv = val.intent.to_numpy()[peek]
                log(f"  peek at {len(peek):,} val rows: accuracy {(pp.argmax(1) == yv).mean():.4f}, log loss {metrics.nll(yv, pp):.4f}")
            if agree(time.time() - last_ckpt > CKPT_MIN * 60):
                save_ckpt(ep, step + 1, done, best)
                last_ckpt = time.time()
            if agree(time.time() - START + time_left_for_scoring() > HOURS * 3600):
                log(f"time budget reached after {done / steps_per_epoch:.2f} epochs, stopping training")
                out_of_time = True
                break
        pv, bv, eval_rate = predict(ev["val"], np.arange(len(val)), name="val")
        vloss = metrics.nll(val.intent.to_numpy(), pv)
        log(f"epoch {ep + 1} done in {(time.time() - t0) / 60:.0f} min, val intent log loss {vloss:.4f}, "
            f"val accuracy {(pv.argmax(1) == val.intent).mean():.4f}")
        if best is None or vloss < best["vloss"]:
            best = {"vloss": vloss, "ep": ep + 1, "seen": done / steps_per_epoch}
            if main:
                torch.save(trainable_state(), BEST)
                np.save(os.path.join(OUT, "best_val.npy"), np.column_stack([pv, bv]))
            log(f"  best so far, saved ({best['seen']:.2f} epochs of training seen)")
        barrier()
        if out_of_time:
            save_ckpt(ep, step + 1, done, best)
            break
        if ep + 1 < EPOCHS:
            save_ckpt(ep + 1, 0, done, best)
            last_ckpt = time.time()

    # ---- scoring ------------------------------------------------------------------------------------------
    net.load_state_dict(torch.load(BEST, map_location=dev), strict=False)
    pvbv = np.load(os.path.join(OUT, "best_val.npy"))
    pv, bv = pvbv[:, :K], pvbv[:, K]
    t_int = metrics.temperature(val.intent.to_numpy(), pv)
    t_bulk = metrics.temperature(val.bulk.to_numpy(), np.column_stack([1 - bv, bv]))
    res = {"model": MODEL, "cap": CAP, "best_epoch": best["ep"], "epochs_seen": best["seen"], "complete": not out_of_time, "seed": SEED,
           "train_rows": len(train), "holdout": HOLDOUT, "gpus": world, "body_tokens": BODY_TOK, "gmail": meta["gmail"], "bad_steps": bad_steps,
           "fla": env("KEVRA_FLA_NOTE", ""), "temperature_intent": t_int, "temperature_bulk": t_bulk, "intent": {}, "bulk": {}}
    for s, d in splits.items():
        log(f"scoring {s} ({len(d):,} rows)")
        p, b = (pv, bv) if s == "val" else predict(ev[s], np.arange(len(d)), name=s)[:2]
        if not main:
            continue
        pc = metrics.scale(p, t_int)
        bc = metrics.scale(np.column_stack([1 - b, b]), t_bulk)
        yi, yb = d.intent.to_numpy(), d.bulk.to_numpy()
        r = metrics.summary(yi, pc, CLASSES, HARMFUL)
        r["ece_raw"] = metrics.ece(yi, p)
        res["intent"][s] = r
        res["bulk"][s] = metrics.summary(yb, bc, ["not_bulk", "bulk"])
        log(f"  {s}: accuracy {r['accuracy']:.4f}, macro-F1 {r['macro_f1'] or 0:.3f}, harmful recall {r['harmful_recall'] or 0:.3f}, "
            f"ECE {r['ece']:.4f}, bulk accuracy {res['bulk'][s]['accuracy']:.4f}")
        g = d.is_gmail.to_numpy()
        clef = (d.label_source == "clef").to_numpy()
        tags = [("gmail", g), ("public", ~g), ("clef_labelled", clef)]
        if "from_split" in d.columns:
            tags += [(f"from_{x}", (d.from_split == x).to_numpy()) for x in ("val", "train")]
        for tag, m in tags:
            if m.any() and (~m).any():
                res["intent"][f"{s}:{tag}"] = metrics.summary(yi[m], pc[m], CLASSES, HARMFUL)
        pd.DataFrame({"row_id": d.row_id.to_numpy(), "y": yi, **{f"p_{c}": pc[:, i] for i, c in enumerate(CLASSES)},
                      "p_bulk": bc[:, 1]}).to_parquet(os.path.join(OUT, f"preds_{s}.parquet"), index=False)

    # accuracy at each body budget, on the same val rows
    bud_rows = np.random.default_rng(2).permutation(len(val))[:BUDGET_ROWS]
    res["budgets"] = {}
    for bgt in BUDGETS:
        p, _, rate = predict(ev["val"], bud_rows, budget=bgt)
        if main:
            yv = val.intent.to_numpy()[bud_rows]
            pc = metrics.scale(p, t_int)
            res["budgets"][bgt] = {"accuracy": float((pc.argmax(1) == yv).mean()), "nll": metrics.nll(yv, pc),
                                   "macro_f1": metrics.macro_f1(yv, pc.argmax(1), K), "batched_rows_per_s": rate}
            log(f"  body budget {bgt}: val accuracy {res['budgets'][bgt]['accuracy']:.4f}, log loss {res['budgets'][bgt]['nll']:.4f}")
    barrier()
    if ddp:   # the latency bench runs on rank 0 alone and outlasts the collective timeout, so the group ends here
        dist.destroy_process_group()
        ddp = False

    if main:
        # ---- latency: one email at a time -------------------------------------------------------------
        lat = {"gpu": {}, "cpu": {}}
        rows = np.random.default_rng(3).permutation(len(val))

        def bench(device, n, budget, dtype):
            m = net.to(device)
            times, toks = [], []
            with torch.no_grad():
                for j, i in enumerate(rows[:n + 3]):
                    x, s1, s2 = collate([build(ev["val"], i, budget)])
                    x, s1, s2 = x.to(device), s1.to(device), s2.to(device)
                    if device != "cpu":
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    with torch.autocast("cuda" if device != "cpu" else "cpu", dtype=dtype, enabled=device != "cpu"):
                        li, lb = m(x, s1, s2)
                        torch.softmax(li, -1).cpu()
                    if device != "cpu":
                        torch.cuda.synchronize()
                    if j >= 3:   # the first three warm up
                        times.append((time.perf_counter() - t) * 1000)
                        toks.append(x.shape[1])
            a = np.array(times)
            return {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                    "mean_ms": float(a.mean()), "prompt_tokens_mean": float(np.mean(toks)), "prompt_tokens_max": int(np.max(toks))}

        model.eval()
        for m in ckpt_mods:
            m.gradient_checkpointing = False
        for bgt in BUDGETS:
            lat["gpu"][bgt] = bench(dev, BENCH_GPU, bgt, amp_dtype)
            log(f"  latency GPU, body {bgt}: p50 {lat['gpu'][bgt]['p50_ms']:.0f} ms, p95 {lat['gpu'][bgt]['p95_ms']:.0f} ms, "
                f"{lat['gpu'][bgt]['prompt_tokens_mean']:.0f} tokens")
        # The CPU bench runs in its own process with flash-linear-attention blocked: those kernels are GPU-only
        # (the first probe crashed calling them on CPU tensors), and a CPU deployment wouldn't have them anyway.
        import pickle
        state_p, inp_p = os.path.join(OUT, "_cpu_state.pt"), os.path.join(OUT, "_cpu_inputs.pkl")
        torch.save({k: v.detach().float().cpu() for k, v in net.dec.state_dict().items()}, state_p)
        pickle.dump({"model": MODEL, "oi": OPT_I, "ob": OPT_B, "inputs": {b: [build(ev["val"], i, b) for i in rows[:BENCH_CPU + 2]]
                                                                     for b in BUDGETS}}, open(inp_p, "wb"))
        r = subprocess.run([sys.executable, "-c", CPU_BENCH, state_p, inp_p], capture_output=True, text=True)
        for p in (state_p, inp_p):
            os.remove(p)
        if r.returncode != 0:
            log(f"  CPU latency bench failed: {r.stderr[-1500:]}")
            lat["cpu"], lat["cpu_threads"] = {}, None
        else:
            got = json.loads(r.stdout.strip().splitlines()[-1])
            lat["cpu"], lat["cpu_threads"] = {int(k): v for k, v in got["cpu"].items()}, got["threads"]
            for bgt, v in lat["cpu"].items():
                log(f"  latency CPU ({lat['cpu_threads']} threads), body {bgt}: p50 {v['p50_ms']:.0f} ms, p95 {v['p95_ms']:.0f} ms")
        lat["gpu_name"] = torch.cuda.get_device_name(rank) if use_amp else None
        json.dump(lat, open(os.path.join(OUT, "latency.json"), "w"), indent=1)
        res["latency"] = lat
        res["minutes"] = (time.time() - START) / 60
        json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=1, default=float)
        write_report(res, CLASSES, out_of_time)
        if KEEP:
            sd = {k: v.half() for k, v in net.to("cpu").dec.state_dict().items()}
            torch.save({"decoder": sd, "model": MODEL, "intent_options": INTENT_OPTS, "bulk_options": BULK_OPTS,
                        "prompt": {"pre": PRE, "body_label": BODY_LABEL, "tail": TAIL, "mid": MID},
                        "body_tokens": BODY_TOK, "temperature_intent": t_int, "temperature_bulk": t_bulk},
                       os.path.join(OUT, "kevra_stage1.pt"))
        if not out_of_time:
            for p in (CKPT, BEST, os.path.join(OUT, "best_val.npy")):
                if os.path.exists(p):
                    os.remove(p)
        log("done")


CPU_BENCH = r"""
import json, os, pickle, sys, time
sys.modules["fla"] = None            # GPU-only kernels: transformers falls back to its pure-torch path
sys.modules["causal_conv1d"] = None
import numpy as np, torch
from transformers import AutoModelForCausalLM
state, inp = torch.load(sys.argv[1], map_location="cpu"), pickle.load(open(sys.argv[2], "rb"))
torch.set_num_threads(os.cpu_count() or 4)
dec = AutoModelForCausalLM.from_pretrained(inp["model"], dtype=torch.float32).get_decoder()
dec.load_state_dict(state)
dec.eval()
w = dec.get_input_embeddings().weight
oi = torch.tensor(inp["oi"])
out = {}
with torch.no_grad():
    for b, rows in inp["inputs"].items():
        times, toks = [], []
        for j, (x, s1, s2) in enumerate(rows):
            t = time.perf_counter()
            h = dec(input_ids=torch.tensor(x, dtype=torch.long)[None], use_cache=False).last_hidden_state[0]
            torch.softmax(h[s1] @ w[oi].T, -1)
            if j >= 2:
                times.append((time.perf_counter() - t) * 1000)
                toks.append(len(x))
        a = np.array(times)
        out[b] = {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                  "mean_ms": float(a.mean()), "prompt_tokens_mean": float(np.mean(toks))}
print(json.dumps({"cpu": out, "threads": torch.get_num_threads()}))
"""


def write_report(res, CLASSES, out_of_time):
    def f(v, pct=False):
        return "–" if v is None else (f"{v:.1%}" if pct else f"{v:.3f}")

    md = [f"# Kevra stage 1: {res['model']}\n",
          ("" if not out_of_time else f"**Incomplete run: the time budget stopped training after {res['epochs_seen']:.2f} epochs. "
           "ckpt.pt and best.pt are kept for a run with KEVRA_RESUME=1.**\n\n") +
          f"Best epoch {res['best_epoch']} ({res['epochs_seen']:.2f} epochs seen), {res['train_rows']:,} training rows, body budget "
          f"{res['body_tokens']} tokens, {res['gpus']} GPU(s), {res['minutes']:.0f} min, Gmail {res['gmail']}d, "
          f"{res['bad_steps']} steps skipped for non-finite answers. {res['fla']}. Temperatures: intent "
          f"{res['temperature_intent']:.2f}, bulk {res['temperature_bulk']:.2f}. Scores are agreement with Clef's confident "
          "labels. Rows labelled by rule are easy by construction (the history line says whether the author wrote to the "
          "sender), so `:clef_labelled` rows leave them out.\n",
          "| split | n | accuracy | macro-F1 | harmful recall | harmless called harmful | ECE | ECE raw | Brier | bulk accuracy |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s, m in res["intent"].items():
        bk = res["bulk"].get(s, {})
        md.append(f"| {s} | {m['n']:,} | {f(m['accuracy'], 1)} | {f(m['macro_f1'])} | {f(m['harmful_recall'], 1)} | "
                  f"{f(m['harmless_called_harmful'], 1)} | {f(m['ece'])} | {f(m.get('ece_raw'))} | {f(m['brier'])} | "
                  f"{f(bk.get('accuracy'), 1)} |")
    names = [s for s in res["intent"] if ":" not in s]
    md += ["\nPer intent, recall / precision (support):\n", "| intent | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c in CLASSES:
        cells = []
        for s in names:
            pc = res["intent"][s]["per_class"][c]
            cells.append(f"{f(pc['recall'], 1)} / {f(pc['precision'], 1)} ({pc['support']:,})" if pc["support"] else "–")
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md += ["\nBody budget (val sample, same trained model):\n", "| body tokens | accuracy | log loss | macro-F1 |", "|---|---|---|---|"]
    for b, r in res["budgets"].items():
        md.append(f"| {b} | {f(r['accuracy'], 1)} | {f(r['nll'])} | {f(r['macro_f1'])} |")
    lat = res["latency"]
    md += [f"\nLatency, one email at a time (GPU {lat['gpu_name']}, CPU {lat['cpu_threads']} threads):\n",
           "| body tokens | prompt tokens (mean) | GPU p50 ms | GPU p95 ms | CPU p50 ms | CPU p95 ms |", "|---|---|---|---|---|---|"]
    for b in lat["gpu"]:
        g, c = lat["gpu"][b], lat["cpu"].get(b, {})
        md.append(f"| {b} | {g['prompt_tokens_mean']:.0f} | {g['p50_ms']:.0f} | {g['p95_ms']:.0f} | "
                  f"{c.get('p50_ms', float('nan')):.0f} | {c.get('p95_ms', float('nan')):.0f} |")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    os.environ["KEVRA_CHILD"] = "1"
    n = torch.cuda.device_count()
    if n > 1:
        mp.spawn(run, args=(n,), nprocs=n, join=True)
    else:
        run(0, 1)
