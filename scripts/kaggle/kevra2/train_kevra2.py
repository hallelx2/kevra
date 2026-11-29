"""Kevra stage 2, run as a Kaggle GPU script (training-plan.md section 6, stage 2; Linear HAL-6312).

Stage 2 starts from the stage 1 weights (kevra_stage1.pt, a private dataset) and adds two answer slots:

    ... Intent:[slot 1] -
    Is it bulk mail, sent to many people at once? Bulk:[slot 2] -
    Does the recipient want mail like this from this sender? Interest:[slot 3] -
    What should happen to it: inbox, promotions, warn, quarantine or block? Action:[slot 4]

Each slot is read as in stage 1: the hidden state there times the frozen embedding rows of that question's option
words (" wanted", " neutral", " unwanted"; " inbox", " promotions", " warn", " quarantine", " block", each one
Qwen token). The prefix up to slot 2 is stage 1's prompt token for token, so stage 1's answers carry over.

The action is trained on the decision, against the draft cost table (mailrow/decision.py, shipped with the data):
the cost of action a for an email is sum_i t_i * COST[row(intent i, interest), a], t the intent targets. A row's
cost needs its interest unless nearly all its intent mass is harmful or bulk unsolicited. Rows with unknown
interest are costed with an interest prior (per intent, the share of wanted / neutral / unwanted among training
rows whose interest is known) under KEVRA_UNKNOWN=prior, or left out of the action loss under KEVRA_UNKNOWN=skip.

Two variants of the action loss, KEVRA_VARIANT:
  grpo   GRPO on the one-token action: KEVRA_G actions sampled from the model's own action distribution per email,
         reward minus their cost, advantage the reward against the group's mean over the group's spread, loss
         minus the advantage-weighted log probability. One update per sample (on-policy), so the clipped ratio is
         1 and drops out. No extra forward passes: the G samples share the one forward pass.
  exact  the expected cost under the model's action distribution, sum_a pi(a) cost(a), minimised directly. The
         same objective GRPO estimates, with no sampling noise; possible because there are only five actions.
A per-email constant in the reward cancels under GRPO's group baseline, so calibration can't live in the reward:
it is a loss term of its own, a Brier score on the intent and interest answers (KEVRA_BRIER), next to their
log losses. The intent and bulk losses of stage 1 stay on as the anchor that keeps stage 1's judgements (there is
no reference model to take a KL against: stage 1 had no action slot).

Interest is trained with cross-entropy on rows whose interest is known (Gmail only), weighted by the square root
of its inverse frequency. Action costs are divided by KEVRA_COST_SCALE (20, the table's largest) inside the loss.

Rows: training rows with known interest are kept up to KEVRA_CAP_KNOWN per (intent, interest), the rest up to
KEVRA_CAP per intent. Every kept row is weighted up by full / kept within its stratum, so each loss still sees the
full training distribution. Intent rows carry stage 1's class weights on top.

Scoring, on every split: intent and bulk as in stage 1, interest on rows where it is known, and the decision under
five policies (decision.decision_report): the model's own action ("model"); the policy in code, argmin of expected
cost from the model's calibrated intent and interest ("code"); the policy in code with the interest prior in place
of the interest answer ("code_prior", what any intent-only model can do, stage 1 included); the cheapest action
given the labels ("oracle", a floor); and inbox for everything ("inbox").

Writes to /kaggle/working: metrics.json, report.md, preds_<split>.parquet, latency.json, train_log.txt, and
kevra_stage2.pt unless KEVRA_KEEP_WEIGHTS=0.

Settings (RUN below or the environment), as stage 1 where the name is the same:
  KEVRA_VARIANT (grpo | exact), KEVRA_G (8), KEVRA_UNKNOWN (prior | skip), KEVRA_CAP (3000), KEVRA_CAP_KNOWN (3000), KEVRA_LR (5e-6),
  KEVRA_W_ACTION (1.0), KEVRA_W_INTEREST (1.0), KEVRA_BRIER (0.5), KEVRA_COST_SCALE (20), KEVRA_ENTROPY (0.0),
  KEVRA_MODEL, KEVRA_BODY_TOKENS (512), KEVRA_EPOCHS (1), KEVRA_BATCH (32), KEVRA_MICRO (4), KEVRA_OPTIM (adamw8bit),
  KEVRA_DROP (0.1), KEVRA_HOURS (11), KEVRA_LIMIT, KEVRA_SEED, KEVRA_EVAL_BATCH (16), KEVRA_LOG_EVERY (20),
  KEVRA_PEEK_EVERY (300), KEVRA_CKPT_MIN (45), KEVRA_RESUME, KEVRA_KEEP_WEIGHTS (1), KEVRA_FLA (1), KEVRA_MAX_BAD,
  KEVRA_BENCH_BUDGETS (256,512), KEVRA_BENCH_GPU (100), KEVRA_BENCH_CPU (10), KEVRA_INIT (kevra_stage1.pt: the
  file name looked for among the inputs; "none" starts from the base model, for a probe).
"""
RUN = {}   # the push step writes this run's settings here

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
    import transformers
    if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 0):
        pip("-U", "transformers>=5")
    if env("KEVRA_OPTIM", "adamw8bit") == "adamw8bit":
        pip("bitsandbytes")
    if env("KEVRA_FLA", "1") == "1":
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
        except Exception as e:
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
BATCH, MICRO, LR = int(env("KEVRA_BATCH", 32)), int(env("KEVRA_MICRO", 4)), float(env("KEVRA_LR", 5e-6))
OPTIM, DROP = env("KEVRA_OPTIM", "adamw8bit"), float(env("KEVRA_DROP", 0.1))
HOURS, LIMIT, SEED = float(env("KEVRA_HOURS", 11)), int(env("KEVRA_LIMIT", 0)), int(env("KEVRA_SEED", 0))
CAP, CAP_KNOWN = int(env("KEVRA_CAP", 3000)), int(env("KEVRA_CAP_KNOWN", 3000))
VARIANT, G, UNKNOWN_MODE = env("KEVRA_VARIANT", "grpo"), int(env("KEVRA_G", 8)), env("KEVRA_UNKNOWN", "prior")
W_ACT, W_INTEREST = float(env("KEVRA_W_ACTION", 1.0)), float(env("KEVRA_W_INTEREST", 1.0))
BRIER, COST_SCALE, ENTROPY = float(env("KEVRA_BRIER", 0.5)), float(env("KEVRA_COST_SCALE", 20)), float(env("KEVRA_ENTROPY", 0.0))
INIT = env("KEVRA_INIT", "kevra_stage1.pt")
EVAL_BATCH = int(env("KEVRA_EVAL_BATCH", 16))
LOG_EVERY, PEEK_EVERY = int(env("KEVRA_LOG_EVERY", 20)), int(env("KEVRA_PEEK_EVERY", 300))
CKPT_MIN, RESUME = float(env("KEVRA_CKPT_MIN", 45)), env("KEVRA_RESUME", "0") == "1"
KEEP, MAX_BAD = env("KEVRA_KEEP_WEIGHTS", "1") == "1", float(env("KEVRA_MAX_BAD", 0.01))
BUDGETS = [int(x) for x in env("KEVRA_BENCH_BUDGETS", "256,512").split(",")]
BENCH_GPU, BENCH_CPU = int(env("KEVRA_BENCH_GPU", 100)), int(env("KEVRA_BENCH_CPU", 10))
if VARIANT not in ("grpo", "exact"):
    raise SystemExit(f"KEVRA_VARIANT must be grpo or exact, not {VARIANT}")
if UNKNOWN_MODE not in ("prior", "skip"):
    raise SystemExit(f"KEVRA_UNKNOWN must be prior or skip, not {UNKNOWN_MODE}")
MAX_BODY = max([BODY_TOK] + BUDGETS)

PRE = "Email\n"
BODY_LABEL = "Body:\n"
TAIL = ("\n\nWhat kind of email is this? A malware delivery, B credential phishing, C impersonation, D extortion, "
        "E advance-fee fraud, F transactional, G marketing, H bulk unsolicited, I cold outreach, J personal or work.\n"
        "Intent:")
MID = " -\nIs it bulk mail, sent to many people at once? Bulk:"
MID_INTEREST = " -\nDoes the recipient want mail like this from this sender? Interest:"
MID_ACTION = " -\nWhat should happen to it: inbox, promotions, warn, quarantine or block? Action:"
INTENT_OPTS = [" A", " B", " C", " D", " E", " F", " G", " H", " I", " J"]
BULK_OPTS = [" no", " yes"]
INTEREST_OPTS = [" wanted", " neutral", " unwanted"]
ACTION_OPTS = [" inbox", " promotions", " warn", " quarantine", " block"]
FACTS_NA, HIST_NA = "Facts: not available\n", "Recipient history: not available\n"
POLICIES = ("model", "code", "code_prior", "oracle", "inbox")


def run(rank, world):
    import decision as D  # noqa: E402  (mailrow/decision.py, shipped with the dataset)
    import metrics        # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    ddp = world > 1
    if ddp:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29513")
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
        if not ddp:
            return flag
        t = torch.tensor([1 if flag else 0], device=dev)
        dist.broadcast(t, 0)
        return bool(t.item())

    # ---- data ----------------------------------------------------------------------------------------
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    CLASSES = meta["classes"]
    K = len(CLASSES)
    if CLASSES != D.CLASSES:
        raise SystemExit(f"the data's classes {CLASSES} differ from decision.py's {D.CLASSES}")
    splits = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(DATA, "*.parquet")))}
    if "interest" not in splits["train"].columns:
        raise SystemExit("the data has no interest column; re-export with scripts/kaggle/export_kevra.py")
    if LIMIT:
        splits = {s: d.sample(min(len(d), LIMIT), random_state=SEED) for s, d in splits.items()}
    splits = {s: d.reset_index(drop=True) for s, d in splits.items()}
    log(f"model {MODEL}, data {meta}, {env('KEVRA_FLA_NOTE', 'not tried')}")
    log(f"variant {VARIANT}" + (f" (G {G})" if VARIANT == "grpo" else "") + f", unknown interest: {UNKNOWN_MODE}, "
        f"weights action {W_ACT}, interest {W_INTEREST}, Brier {BRIER}, cost scale {COST_SCALE}, entropy {ENTROPY}")
    for s, d in splits.items():
        q = np.bincount(d.interest.to_numpy() + 1, minlength=4)
        log(f"  {s}: {len(d):,} rows, {int(d.is_gmail.sum()):,} Gmail; interest unknown {q[0]:,}, wanted {q[1]:,}, "
            f"neutral {q[2]:,}, unwanted {q[3]:,}")
    train = splits.pop("train")
    T_all = np.stack(train.t_intent.to_numpy()).astype(np.float64)
    prior = D.interest_prior(T_all, train.interest.to_numpy())
    log("interest prior from training rows with known interest (wanted / neutral / unwanted): " +
        "; ".join(f"{c} {prior[i, 0]:.2f}/{prior[i, 1]:.2f}/{prior[i, 2]:.2f}" for i, c in enumerate(CLASSES) if i in set(D.DEP)))

    n_full_int = np.bincount(train.intent, minlength=K).astype(float)
    class_w = np.where(n_full_int > 0, np.sqrt(n_full_int.max() / np.maximum(n_full_int, 1)), 0.0)
    # strata: (intent, interest) with interest -1 for unknown; unknown rows capped at CAP per intent, known rows at
    # CAP_KNOWN per (intent, interest); each kept row weighted up by full / kept within its stratum
    stratum_all = train.intent.to_numpy() * 4 + train.interest.to_numpy() + 1
    n_full = np.bincount(stratum_all, minlength=4 * K).astype(float)
    rng0 = np.random.default_rng(SEED)
    keep = []
    for st_ in np.flatnonzero(n_full):
        cap = CAP if st_ % 4 == 0 else CAP_KNOWN
        rows_ = rng0.permutation(np.flatnonzero(stratum_all == st_))
        keep.append(rows_[:cap] if cap else rows_)
    train = train.iloc[rng0.permutation(np.concatenate(keep))].reset_index(drop=True)
    known = train.interest.to_numpy() >= 0
    stratum = train.intent.to_numpy() * 4 + train.interest.to_numpy() + 1
    n_kept = np.bincount(stratum, minlength=4 * K).astype(float)
    undo = np.where(n_kept > 0, n_full / np.maximum(n_kept, 1), 0.0)[stratum]     # per row
    T_np = np.stack(train.t_intent.to_numpy()).astype(np.float64)
    costs_np, how = D.cost_vectors(T_np, train.interest.to_numpy(), prior if UNKNOWN_MODE == "prior" else None)
    has_cost = how != "none"
    costs_np = np.nan_to_num(costs_np) / COST_SCALE
    n_int = np.bincount(train.interest.to_numpy()[known], minlength=3).astype(float)
    int_w = np.where(n_int > 0, np.sqrt(n_int.max() / np.maximum(n_int, 1)), 0.0)
    log(f"training rows {len(train):,} of {int(n_full.sum()):,}: {int(known.sum()):,} with known interest (capped at "
        f"{CAP_KNOWN or 'none'} per intent and interest), the rest capped at {CAP or 'none'} per intent. Action loss on {int(has_cost.sum()):,} rows "
        f"({', '.join(f'{h} {int((how == h).sum()):,}' for h in ('known', 'fixed', 'prior', 'none'))}); interest class weights "
        f"{', '.join(f'{n} {w:.2f}' for n, w in zip(D.INTERESTS, int_w))}")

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
    T_MQ, T_MA = one(MID_INTEREST), one(MID_ACTION)
    T_FNA, T_HNA = one(FACTS_NA), one(HIST_NA)
    OPT_I, OPT_B, OPT_Q, OPT_A = single(INTENT_OPTS), single(BULK_OPTS), single(INTEREST_OPTS), single(ACTION_OPTS)
    PAD = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    t0 = time.time()

    def tokenise(d):
        return {"head": ids(d["head"]), "facts": ids(d["facts"]), "hist": ids(d["history"]),
                "body": [x[:MAX_BODY] for x in ids(d["body"].str.slice(0, MAX_BODY * 8))],
                "hist_na": (d["history"] == HIST_NA).to_numpy()}

    tr = tokenise(train)
    ev = {s: tokenise(d) for s, d in splits.items()}

    def build(t, i, budget, drop_rng=None):
        """Token ids and the four slot positions."""
        facts, hist = t["facts"][i], t["hist"][i]
        if drop_rng is not None:
            if drop_rng.random() < DROP:
                facts = T_FNA
            if not t["hist_na"][i] and drop_rng.random() < DROP:
                hist = T_HNA
        a = np.concatenate([T_PRE, t["head"][i], facts, hist, T_BODY, t["body"][i][:budget], T_TAIL])
        s1 = len(a) - 1
        s2 = s1 + len(T_MID)
        s3 = s2 + len(T_MQ)
        s4 = s3 + len(T_MA)
        return np.concatenate([a, T_MID, T_MQ, T_MA]), (s1, s2, s3, s4)

    lens = np.array([len(build(tr, i, BODY_TOK)[0]) for i in range(len(train))])
    log(f"tokenised in {time.time() - t0:.0f} s: prompt tokens at body budget {BODY_TOK}: median {int(np.median(lens))}, "
        f"p95 {int(np.percentile(lens, 95))}, max {lens.max()}")

    def collate(seqs):
        m = max(len(x[0]) for x in seqs)
        a = np.full((len(seqs), m), PAD, dtype=np.int64)
        for i, (x, _) in enumerate(seqs):
            a[i, :len(x)] = x
        slots = torch.tensor([x[1] for x in seqs], device=dev)   # (n, 4)
        return torch.from_numpy(a).to(dev, non_blocking=True), slots

    # ---- model -----------------------------------------------------------------------------------------
    class Kevra(nn.Module):
        def __init__(self):
            super().__init__()
            full = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
            full.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.dec = full.get_decoder()
            del full
            self.dec.get_input_embeddings().weight.requires_grad_(False)
            for name, o in (("oi", OPT_I), ("ob", OPT_B), ("oq", OPT_Q), ("oa", OPT_A)):
                self.register_buffer(name, torch.tensor(o), persistent=False)

        def forward(self, x, slots):
            h = self.dec(input_ids=x, use_cache=False).last_hidden_state
            r = torch.arange(x.shape[0], device=x.device)
            w = self.dec.get_input_embeddings().weight
            return tuple((h[r, slots[:, j]] @ w[o].T).float() for j, o in enumerate((self.oi, self.ob, self.oq, self.oa)))

    net = Kevra().to(dev)
    init_note = "base model (no stage 1 weights)"
    if INIT != "none":
        found = sorted(glob.glob(f"/kaggle/input/**/{INIT}", recursive=True)) or sorted(glob.glob(INIT))
        if not found:
            raise SystemExit(f"KEVRA_INIT={INIT} not found among the inputs")
        ck = torch.load(found[0], map_location="cpu", weights_only=False)
        if ck["prompt"] != {"pre": PRE, "body_label": BODY_LABEL, "tail": TAIL, "mid": MID}:
            raise SystemExit(f"stage 1 was trained on another prompt: {ck['prompt']}")
        if ck["intent_options"] != INTENT_OPTS or ck["bulk_options"] != BULK_OPTS or ck["model"] != MODEL:
            raise SystemExit("stage 1's options or base model differ from this script's")
        missing, unexpected = net.dec.load_state_dict({k: v.float() for k, v in ck["decoder"].items()}, strict=False)
        if unexpected or [m for m in missing if not m.endswith("embed_tokens.weight")]:
            raise SystemExit(f"stage 1 state does not fit: missing {missing[:5]}, unexpected {unexpected[:5]}")
        init_note = f"stage 1 weights from {found[0]} (stage 1 temperatures: intent {ck['temperature_intent']:.2f})"
        del ck
    log(f"initialised from {init_note}")
    ckpt_mods = [m for m in net.modules() if getattr(m, "gradient_checkpointing", False)]
    params = [p for p in net.parameters() if p.requires_grad]
    model = nn.parallel.DistributedDataParallel(net, device_ids=[rank]) if ddp else net
    if main and use_amp:
        g = torch.cuda.get_device_properties(rank)
        log(f"{world} x {g.name}, compute {g.major}.{g.minor}, {g.total_memory / 2**30:.1f} GB, autocast {amp_dtype}, "
            f"torch {torch.__version__}, transformers {__import__('transformers').__version__}")
    if OPTIM == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=LR, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / BATCH)
    steps = EPOCHS * steps_per_epoch
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * steps)), steps)
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    tt = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt, device=dev)   # noqa: E731
    T_int, y_int, y_bulk = tt(T_np), tt(train.intent.to_numpy(), torch.long), tt(train.bulk_p.to_numpy())
    y_q = tt(np.maximum(train.interest.to_numpy(), 0), torch.long)
    W_I = tt(class_w[train.intent.to_numpy()] * undo)             # intent: class weight and the cap undone
    W_B = tt(undo)                                                 # bulk: the cap undone
    W_Q = tt(np.where(known, int_w[np.maximum(train.interest.to_numpy(), 0)] * undo, 0.0))
    W_A = tt(np.where(has_cost, undo, 0.0))                        # action: the true mix of emails; costs do the rest
    C_A = tt(costs_np)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    log(f"{EPOCHS} epoch(s) x {steps_per_epoch:,} steps of {BATCH} rows ({BATCH // world} per GPU), micro {MICRO}, "
        f"body budget {BODY_TOK}, lr {LR}, optimiser {OPTIM}, feature dropout {DROP}")

    def gpu_mem():
        if not use_amp:
            return ""
        return f"GPU {torch.cuda.memory_allocated(rank) / 2**30:.1f}/{torch.cuda.max_memory_allocated(rank) / 2**30:.1f} GB"

    @torch.no_grad()
    def predict(t, idx_rows, budget=BODY_TOK, name=""):
        """Softmax answers for rows idx_rows of tokenised split t: intent (n, K), bulk yes (n,), interest (n, 3), action (n, 5)."""
        model.eval()
        order = np.asarray(idx_rows)[np.argsort([len(t["body"][i][:budget]) + len(t["head"][i]) for i in idx_rows], kind="stable")]
        mine = order[rank::world]
        outs, t0, nb = [[], [], [], []], time.time(), 0
        for k in range(0, len(mine), EVAL_BATCH):
            x, sl = collate([build(t, i, budget) for i in mine[k:k + EVAL_BATCH]])
            with torch.autocast("cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                ls = net(x, sl)
            for j, l in enumerate(ls):
                p = torch.softmax(l, -1)
                outs[j].append((p[:, 1] if j == 1 else p).cpu().numpy())
            nb += 1
            if name and nb % 100 == 0:
                log(f"  scoring {name}: {min(k + EVAL_BATCH, len(mine)) * world:,}/{len(order):,} "
                    f"({min(k + EVAL_BATCH, len(mine)) * world / (time.time() - t0):.0f} rows/s)")
        widths = (K, None, 3, 5)
        outs = [np.concatenate(o) if o else (np.zeros((0, w)) if w else np.zeros(0)) for o, w in zip(outs, widths)]
        if ddp:
            got = [None] * world
            dist.all_gather_object(got, (mine, outs))
            mine = np.concatenate([g_[0] for g_ in got])
            outs = [np.concatenate([g_[1][j] for g_ in got]) for j in range(4)]
        model.train()
        pos = {r: j for j, r in enumerate(mine)}
        sel = np.array([pos[r] for r in idx_rows], dtype=np.int64)
        return [o[sel] for o in outs], len(order) / max(time.time() - t0, 1e-9)

    bad_steps = 0

    def train_step(idx, step_rng):
        nonlocal bad_steps
        sums = [W[idx].sum().clamp_min(1e-8) for W in (W_I, W_B, W_Q, W_A)]
        local = idx[rank::world]
        opt.zero_grad(set_to_none=True)
        total, finite = np.zeros(5), True
        chunks = [local[k:k + MICRO] for k in range(0, len(local), MICRO)]
        for c, part in enumerate(chunks):
            x, sl = collate([build(tr, i, BODY_TOK, step_rng) for i in part])
            ctx = model.no_sync() if ddp and c < len(chunks) - 1 else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    li, lb, lq, la = model(x, sl)
                finite = finite and all(bool(torch.isfinite(l).all()) for l in (li, lb, lq, la))
                pt = torch.as_tensor(part, device=dev)
                # anchor: stage 1's intent and bulk losses, plus Brier on intent
                lp_i = torch.log_softmax(li, -1)
                l_int = -(T_int[pt] * lp_i).sum(1) + BRIER * ((lp_i.exp() - T_int[pt]) ** 2).sum(1)
                l_bulk = bce(lb[:, 1] - lb[:, 0], y_bulk[pt])
                # interest: log loss and Brier on rows where it is known (weight 0 elsewhere)
                lp_q = torch.log_softmax(lq, -1)
                oh_q = nn.functional.one_hot(y_q[pt], 3).float()
                l_q = -(oh_q * lp_q).sum(1) + BRIER * ((lp_q.exp() - oh_q) ** 2).sum(1)
                # the decision
                lp_a = torch.log_softmax(la, -1)
                pa, ca = lp_a.exp(), C_A[pt]
                if VARIANT == "exact":
                    l_a = (pa * ca).sum(1)
                    sampled = l_a.detach()
                else:
                    a = torch.multinomial(pa.detach(), G, replacement=True)              # (n, G)
                    r = -ca.gather(1, a)
                    sd = r.std(1, keepdim=True)
                    adv = torch.where(sd > 1e-6, (r - r.mean(1, keepdim=True)) / (sd + 1e-4), torch.zeros_like(r))
                    l_a = -(adv * lp_a.gather(1, a)).mean(1)
                    sampled = -r.mean(1)
                if ENTROPY:
                    l_a = l_a + ENTROPY * (pa * lp_a).sum(1)
                parts = [(l_int * W_I[pt]).sum() / sums[0], (l_bulk * W_B[pt]).sum() / sums[1],
                         W_INTEREST * (l_q * W_Q[pt]).sum() / sums[2], W_ACT * (l_a * W_A[pt]).sum() / sums[3]]
                loss = sum(parts) * world
                scaler.scale(loss).backward()
                total[:4] += [p.item() for p in parts]
                total[4] += float((sampled * W_A[pt]).sum() / sums[3]) * COST_SCALE
        if ddp:
            f = torch.tensor([1.0 if finite else 0.0], device=dev)
            dist.all_reduce(f, op=dist.ReduceOp.MIN)
            finite = bool(f.item())
            tl = torch.tensor(total, device=dev)
            dist.all_reduce(tl)
            total = tl.cpu().numpy()
        if not finite:
            bad_steps += 1
            opt.zero_grad(set_to_none=True)
            scaler.update(scaler.get_scale() / 2) if scaler.is_enabled() else None
            sched.step()
            return None, float("nan")
        scaler.unscale_(opt)
        gnorm = nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt)
        scaler.update()
        sched.step()
        return total, gnorm

    # ---- checkpoints -----------------------------------------------------------------------------------
    CKPT, BEST = os.path.join(OUT, "ckpt.pt"), os.path.join(OUT, "best.pt")
    SETTINGS = {"model": MODEL, "body": BODY_TOK, "batch": BATCH, "lr": LR, "seed": SEED, "epochs": EPOCHS, "limit": LIMIT,
                "optim": OPTIM, "drop": DROP, "cap": CAP, "cap_known": CAP_KNOWN, "train_rows": len(train), "world": world, "variant": VARIANT,
                "g": G, "unknown": UNKNOWN_MODE, "w_action": W_ACT, "w_interest": W_INTEREST, "brier": BRIER,
                "cost_scale": COST_SCALE, "entropy": ENTROPY, "init": INIT}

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

    # ---- validation on the decision ----------------------------------------------------------------------
    val = splits["val"]
    T_val = np.stack(val.t_intent.to_numpy()).astype(np.float64)
    q_val = val.interest.to_numpy()

    def val_decision(outs, rows):
        pi, _, pq, pa = outs
        r_model = D.decision_report(T_val[rows], q_val[rows], pa.argmax(1), prior)
        r_code = D.decision_report(T_val[rows], q_val[rows], D.policy_in_code(pi, pq), prior)
        return r_model, r_code

    peek = np.random.default_rng(1).permutation(len(val))[:1000]
    score_rows = sum(len(d) for d in splits.values())
    predict(ev["val"], peek[:4 * EVAL_BATCH * world])          # warm-up: compiles the Triton kernels
    _, eval_rate = predict(ev["val"], peek[200:400] if len(peek) >= 400 else peek)
    bench_s = 600

    def time_left_for_scoring():
        return 1.3 * score_rows / max(eval_rate, 1e-9) + bench_s

    log(f"scoring speed {eval_rate:.1f} rows/s, {time_left_for_scoring() / 60:.0f} min kept for scoring and the latency bench")
    outs0, _ = predict(ev["val"], peek)
    m0, c0 = val_decision(outs0, peek)
    log(f"  before training, {len(peek):,} val rows: action mean cost {m0['mean_cost_all']:.3f} (actions {m0['actions']}), "
        f"policy in code {c0['mean_cost_all']:.3f}")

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
        t0, total, n, rows = time.time(), np.zeros(5), 0, 0
        plan = epoch_batches(ep)
        first = start_step if ep == start_ep else 0
        for step in range(first, len(plan)):
            parts, gnorm = train_step(plan[step], np.random.default_rng((SEED, ep, step, rank)))
            done, rows = done + 1, rows + len(plan[step])
            if parts is not None:
                total, n = total + parts, n + 1
            if done > 50 and bad_steps / done > MAX_BAD:
                log(f"stopping: {bad_steps} of {done} steps had non-finite answers in {amp_dtype}, over the {MAX_BAD:.0%} allowed")
                raise SystemExit("fp16 overflow")
            if step % LOG_EVERY == 0:
                rate = rows / (time.time() - t0)
                a = total / max(n, 1)
                log(f"epoch {ep + 1}/{EPOCHS} step {step:,}/{steps_per_epoch:,} intent {a[0]:.4f} bulk {a[1]:.4f} "
                    f"interest {a[2]:.4f} action loss {a[3]:.4f}, cost of the actions taken {a[4]:.3f}; grad {gnorm:.2f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {rate:.1f} rows/s, about {(steps - done) * BATCH / max(rate, 1e-9) / 3600:.1f} h "
                    f"left, bad steps {bad_steps}, {gpu_mem()}")
            if step and step % PEEK_EVERY == 0:
                o, _ = predict(ev["val"], peek)
                mm, cc = val_decision(o, peek)
                yv = val.intent.to_numpy()[peek]
                log(f"  peek at {len(peek):,} val rows: intent accuracy {(o[0].argmax(1) == yv).mean():.4f}; action mean cost "
                    f"{mm['mean_cost_all']:.3f} (harmful in inbox {mm['harmful_in_inbox']}, wanted blocked {mm['wanted_blocked']}, "
                    f"actions {mm['actions']}); policy in code {cc['mean_cost_all']:.3f}")
            if agree(time.time() - last_ckpt > CKPT_MIN * 60):
                save_ckpt(ep, step + 1, done, best)
                last_ckpt = time.time()
            if agree(time.time() - START + time_left_for_scoring() > HOURS * 3600):
                log(f"time budget reached after {done / steps_per_epoch:.2f} epochs, stopping training")
                out_of_time = True
                break
        outs, eval_rate = predict(ev["val"], np.arange(len(val)), name="val")
        mm, cc = val_decision(outs, np.arange(len(val)))
        vcost = mm["mean_cost_all"]
        log(f"epoch {ep + 1} done in {(time.time() - t0) / 60:.0f} min: val action mean cost {vcost:.4f}, policy in code "
            f"{cc['mean_cost_all']:.4f}, intent accuracy {(outs[0].argmax(1) == val.intent).mean():.4f}")
        if best is None or vcost < best["vcost"]:
            best = {"vcost": vcost, "ep": ep + 1, "seen": done / steps_per_epoch}
            if main:
                torch.save(trainable_state(), BEST)
                np.save(os.path.join(OUT, "best_val.npy"), np.column_stack([outs[0], outs[1], outs[2], outs[3]]))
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
    bv = np.load(os.path.join(OUT, "best_val.npy"))
    val_outs = [bv[:, :K], bv[:, K], bv[:, K + 1:K + 4], bv[:, K + 4:K + 9]]
    t_int = metrics.temperature(val.intent.to_numpy(), val_outs[0])
    t_bulk = metrics.temperature(val.bulk.to_numpy(), np.column_stack([1 - val_outs[1], val_outs[1]]))
    kv = q_val >= 0
    t_q = metrics.temperature(q_val[kv], val_outs[2][kv]) if kv.any() else 1.0
    res = {"model": MODEL, "settings": SETTINGS, "init": init_note, "best_epoch": best["ep"], "epochs_seen": best["seen"],
           "complete": not out_of_time, "gpus": world, "gmail": meta["gmail"], "bad_steps": bad_steps,
           "fla": env("KEVRA_FLA_NOTE", ""), "temperature_intent": t_int, "temperature_bulk": t_bulk, "temperature_interest": t_q,
           "prior": prior.tolist(), "cost_table": D.COST.tolist(), "intent": {}, "bulk": {}, "interest": {}, "decision": {}}
    for s, d in splits.items():
        log(f"scoring {s} ({len(d):,} rows)")
        o = val_outs if s == "val" else predict(ev[s], np.arange(len(d)), name=s)[0]
        if not main:
            continue
        pi, pb, pq, pa = o
        pic = metrics.scale(pi, t_int)
        pbc = metrics.scale(np.column_stack([1 - pb, pb]), t_bulk)
        pqc = metrics.scale(pq, t_q)
        yi, yb, yq = d.intent.to_numpy(), d.bulk.to_numpy(), d.interest.to_numpy()
        T = np.stack(d.t_intent.to_numpy()).astype(np.float64)
        res["intent"][s] = metrics.summary(yi, pic, CLASSES, D.HARMFUL)
        res["bulk"][s] = metrics.summary(yb, pbc, ["not_bulk", "bulk"])
        k = yq >= 0
        if k.any():
            res["interest"][s] = metrics.summary(yq[k], pqc[k], D.INTERESTS)
            hk = k & ~d.history.str.contains("first email from this sender").to_numpy()
            if hk.any() and (k & ~hk).any():
                res["interest"][f"{s}:known_sender"] = metrics.summary(yq[hk], pqc[hk], D.INTERESTS)
                res["interest"][f"{s}:first_contact"] = metrics.summary(yq[k & ~hk], pqc[k & ~hk], D.INTERESTS)
        oracle_costs, _ = D.cost_vectors(T, yq, prior)
        acts = {"model": pa.argmax(1), "code": D.policy_in_code(pic, pqc),
                "code_prior": D.expected_cost_prior(pic, prior).argmin(1),
                "oracle": np.nan_to_num(oracle_costs, nan=np.inf).argmin(1), "inbox": np.zeros(len(d), dtype=np.int64)}
        g = d.is_gmail.to_numpy()
        res["decision"][s] = {}
        for name, a in acts.items():
            res["decision"][s][name] = D.decision_report(T, yq, a, prior)
            for tag, m in (("gmail", g), ("public", ~g), ("interest_known", k)):
                if m.any() and (~m).any():
                    res["decision"][s][f"{name}:{tag}"] = D.decision_report(T[m], yq[m], a[m], prior)
        dm, dc = res["decision"][s]["model"], res["decision"][s]["code"]
        log(f"  {s}: intent accuracy {res['intent'][s]['accuracy']:.4f}; mean cost (sure rows) model {dm['mean_cost']:.3f}, "
            f"code {dc['mean_cost']:.3f}, code with prior {res['decision'][s]['code_prior']['mean_cost']:.3f}, oracle "
            f"{res['decision'][s]['oracle']['mean_cost']:.3f}; harmful in inbox model {dm['harmful_in_inbox']}, code "
            f"{dc['harmful_in_inbox']}; wanted blocked model {dm['wanted_blocked']}, code {dc['wanted_blocked']}")
        pd.DataFrame({"row_id": d.row_id.to_numpy(), "y": yi, "interest": yq,
                      **{f"p_{c}": pic[:, i] for i, c in enumerate(CLASSES)}, "p_bulk": pbc[:, 1],
                      **{f"q_{c}": pqc[:, i] for i, c in enumerate(D.INTERESTS)},
                      **{f"a_{c}": pa[:, i] for i, c in enumerate(D.ACTIONS)},
                      **{f"act_{n}": v for n, v in acts.items()}}).to_parquet(os.path.join(OUT, f"preds_{s}.parquet"), index=False)
    barrier()
    if ddp:
        dist.destroy_process_group()
        ddp = False

    if main:
        lat = {"gpu": {}, "cpu": {}}
        rows = np.random.default_rng(3).permutation(len(val))

        def bench(device, n, budget, dtype):
            m = net.to(device)
            times, toks = [], []
            with torch.no_grad():
                for j, i in enumerate(rows[:n + 3]):
                    x, sl = collate([build(ev["val"], i, budget)])
                    x, sl = x.to(device), sl.to(device)
                    if device != "cpu":
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    with torch.autocast("cuda" if device != "cpu" else "cpu", dtype=dtype, enabled=device != "cpu"):
                        ls = m(x, sl)
                        [torch.softmax(l, -1).cpu() for l in ls]
                    if device != "cpu":
                        torch.cuda.synchronize()
                    if j >= 3:
                        times.append((time.perf_counter() - t) * 1000)
                        toks.append(x.shape[1])
            a = np.array(times)
            return {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                    "mean_ms": float(a.mean()), "prompt_tokens_mean": float(np.mean(toks))}

        model.eval()
        for m in ckpt_mods:
            m.gradient_checkpointing = False
        for bgt in BUDGETS:
            lat["gpu"][bgt] = bench(dev, BENCH_GPU, bgt, amp_dtype)
            log(f"  latency GPU, body {bgt}: p50 {lat['gpu'][bgt]['p50_ms']:.0f} ms, p95 {lat['gpu'][bgt]['p95_ms']:.0f} ms")
        import pickle
        state_p, inp_p = os.path.join(OUT, "_cpu_state.pt"), os.path.join(OUT, "_cpu_inputs.pkl")
        torch.save({k: v.detach().float().cpu() for k, v in net.dec.state_dict().items()}, state_p)
        pickle.dump({"model": MODEL, "opts": [OPT_I, OPT_B, OPT_Q, OPT_A],
                     "inputs": {b: [build(ev["val"], i, b) for i in rows[:BENCH_CPU + 2]] for b in BUDGETS}}, open(inp_p, "wb"))
        r = subprocess.run([sys.executable, "-c", CPU_BENCH, state_p, inp_p], capture_output=True, text=True)
        for p in (state_p, inp_p):
            os.remove(p)
        if r.returncode != 0:
            log(f"  CPU latency bench failed: {r.stderr[-1500:]}")
            lat["cpu_threads"] = None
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
        write_report(res, out_of_time)
        if KEEP:
            sd = {k: v.half() for k, v in net.to("cpu").dec.state_dict().items()}
            torch.save({"decoder": sd, "model": MODEL, "intent_options": INTENT_OPTS, "bulk_options": BULK_OPTS,
                        "interest_options": INTEREST_OPTS, "action_options": ACTION_OPTS,
                        "prompt": {"pre": PRE, "body_label": BODY_LABEL, "tail": TAIL, "mid": MID,
                                   "mid_interest": MID_INTEREST, "mid_action": MID_ACTION},
                        "body_tokens": BODY_TOK, "temperature_intent": t_int, "temperature_bulk": t_bulk,
                        "temperature_interest": t_q, "prior": prior.tolist(), "cost_table": D.COST.tolist(),
                        "settings": SETTINGS}, os.path.join(OUT, "kevra_stage2.pt"))
        if not out_of_time:
            for p in (CKPT, BEST, os.path.join(OUT, "best_val.npy")):
                if os.path.exists(p):
                    os.remove(p)
        log("done")


CPU_BENCH = r"""
import json, os, pickle, sys, time
sys.modules["fla"] = None
sys.modules["causal_conv1d"] = None
import numpy as np, torch
from transformers import AutoModelForCausalLM
state, inp = torch.load(sys.argv[1], map_location="cpu"), pickle.load(open(sys.argv[2], "rb"))
torch.set_num_threads(os.cpu_count() or 4)
dec = AutoModelForCausalLM.from_pretrained(inp["model"], dtype=torch.float32).get_decoder()
dec.load_state_dict(state)
dec.eval()
w = dec.get_input_embeddings().weight
opts = [torch.tensor(o) for o in inp["opts"]]
out = {}
with torch.no_grad():
    for b, rows in inp["inputs"].items():
        times, toks = [], []
        for j, (x, slots) in enumerate(rows):
            t = time.perf_counter()
            h = dec(input_ids=torch.tensor(x, dtype=torch.long)[None], use_cache=False).last_hidden_state[0]
            [torch.softmax(h[s] @ w[o].T, -1) for s, o in zip(slots, opts)]
            if j >= 2:
                times.append((time.perf_counter() - t) * 1000)
                toks.append(len(x))
        a = np.array(times)
        out[b] = {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                  "mean_ms": float(a.mean()), "prompt_tokens_mean": float(np.mean(toks))}
print(json.dumps({"cpu": out, "threads": torch.get_num_threads()}))
"""


def write_report(res, out_of_time):
    def f(v, pct=False):
        return "–" if v is None else (f"{v:.1%}" if pct else f"{v:.3f}")

    st = res["settings"]
    md = [f"# Kevra stage 2 ({st['variant']}): {res['model']}\n",
          ("" if not out_of_time else f"**Incomplete run: the time budget stopped training after {res['epochs_seen']:.2f} epochs.**\n\n") +
          f"Initialised from {res['init']}. Variant {st['variant']}" + (f" (G {st['g']})" if st["variant"] == "grpo" else "") +
          f", unknown interest {st['unknown']}, {st['train_rows']:,} training rows, lr {st['lr']}, Brier {st['brier']}, "
          f"{res['gpus']} GPU(s), {res['minutes']:.0f} min, {res['bad_steps']} steps skipped. Temperatures: intent "
          f"{res['temperature_intent']:.2f}, bulk {res['temperature_bulk']:.2f}, interest {res['temperature_interest']:.2f}.\n",
          "Decision, by policy. Mean cost is over rows whose cost needs no interest prior (interest known, or nearly all "
          "harmful or bulk unsolicited); \"all\" adds the rest, costed with the interest prior. Harmful in inbox is the "
          "share of emails whose top Clef intent is harmful that the policy sends to the inbox; wanted blocked the share "
          "of emails from wanted senders sent to quarantine or block.\n",
          "| split | policy | mean cost | regret | mean cost, all | harmful in inbox | harmful reaching user | wanted blocked | wanted not in inbox | actions |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s, by in res["decision"].items():
        for name, r in by.items():
            if ":" in name and not name.endswith(":gmail"):
                continue
            acts = ", ".join(f"{a} {n:,}" for a, n in r["actions"].items() if n)
            md.append(f"| {s} | {name} | {f(r['mean_cost'])} | {f(r['regret'])} | {f(r.get('mean_cost_all'))} | "
                      f"{f(r['harmful_in_inbox'], 1)} | {f(r['harmful_reaching_user'], 1)} | {f(r['wanted_blocked'], 1)} | "
                      f"{f(r['wanted_not_inbox'], 1)} | {acts} |")
    md += ["\nInterest, on rows where it is known:\n", "| split | n | accuracy | macro-F1 | ECE | log loss |", "|---|---|---|---|---|---|"]
    for s, m in res["interest"].items():
        md.append(f"| {s} | {m['n']:,} | {f(m['accuracy'], 1)} | {f(m['macro_f1'])} | {f(m['ece'])} | {f(m.get('nll'))} |")
    md += ["\nIntent and bulk (agreement with Clef's confident labels):\n",
           "| split | n | accuracy | macro-F1 | harmful recall | ECE | bulk accuracy |", "|---|---|---|---|---|---|---|"]
    for s, m in res["intent"].items():
        md.append(f"| {s} | {m['n']:,} | {f(m['accuracy'], 1)} | {f(m['macro_f1'])} | {f(m['harmful_recall'], 1)} | "
                  f"{f(m['ece'])} | {f(res['bulk'][s]['accuracy'], 1)} |")
    lat = res["latency"]
    md += [f"\nLatency, one email at a time, all four answers (GPU {lat['gpu_name']}, CPU {lat.get('cpu_threads')} threads):\n",
           "| body tokens | prompt tokens (mean) | GPU p50 ms | GPU p95 ms | CPU p50 ms | CPU p95 ms |", "|---|---|---|---|---|---|"]
    for b in lat["gpu"]:
        g_, c = lat["gpu"][b], lat["cpu"].get(b, {})
        md.append(f"| {b} | {g_['prompt_tokens_mean']:.0f} | {g_['p50_ms']:.0f} | {g_['p95_ms']:.0f} | "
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
