"""Recipient interest, the draft cost table, and scoring a routing decision (training-plan.md section 6, stage 2).

Interest (intent-codebook.md section 3) is judged only on the author's mailboxes, per sender over time. The
labels come from what the author did, never from Gmail's guesses:

    wanted     the author replied to this email, starred it, filed it under a label of their own, has written
               to this sender before, has replied to earlier mail from them, or read at least half of at least
               5 earlier emails from them
    unwanted   none of the above, and the author deleted this email unread, or left at least 20 earlier emails
               from this sender almost all unread (read share at most 2%)
    neutral    none of the above, with at least 5 earlier emails from this sender
    unknown    everything else: public mail (no recipient) and senders with little history, which includes every
               first contact. Unknown is a label of its own, not a guess

Left out on purpose: Gmail's "important" flag and Spam placement (Gmail's guesses, codebook rule 1), and unread on a
single email (weak evidence: the second account leaves 89% of its mail unread). On the Gmail export, nothing was
trashed, so the unwanted evidence is in practice long unread streaks. The history half of the rule uses the same
hist_ columns the model sees in its "Recipient history" line, so interest on known senders is largely readable from
the prompt. The this-email half (replied, starred, labelled, trashed) is never in the prompt.

Cost of an action given the truth, from the draft table (rows truth, columns action, higher is worse):

                        inbox  promotions  warn  quarantine  block
    harmless, wanted      0        2         3        8        20
    harmless, neutral     0        0         2        6        15
    harmless, unwanted    2        0         1        2         4
    harmful              15       10         3        0         0

Harmful intents take the harmful row whatever the interest. bulk_unsolicited takes the unwanted row whatever the
interest (the table's "incl. bulk unsolicited"). Every other intent takes the row of the recipient's interest. With
soft intent targets t the cost is the expectation: sum over intents of t_i * COST[row(i, interest), action].

When interest is unknown, the cost is still fixed if almost all of the intent mass is on harmful or bulk_unsolicited
(the interest-dependent mass is under DETERMINED_EPS). Otherwise it needs an interest prior: per intent, the share of
wanted, neutral and unwanted among rows whose interest is known (interest_prior).
"""
import numpy as np

# The same lists as mailrow.label (a test keeps them equal). Written out here so this file runs on its own on Kaggle,
# shipped next to the data as metrics.py is.
CLASSES = ["malware_delivery", "credential_phishing", "impersonation", "extortion", "advance_fee_fraud",
           "transactional", "marketing", "bulk_unsolicited", "cold_outreach", "personal_or_work"]
HARMFUL = {"malware_delivery", "credential_phishing", "impersonation", "extortion", "advance_fee_fraud"}
INTERESTS = ["wanted", "neutral", "unwanted"]
ACTIONS = ["inbox", "promotions", "warn", "quarantine", "block"]
UNKNOWN = -1
COST = np.array([[0, 2, 3, 8, 20],
                 [0, 0, 2, 6, 15],
                 [2, 0, 1, 2, 4],
                 [15, 10, 3, 0, 0]], dtype=np.float64)
HARMFUL_ROW = 3
UNWANTED = INTERESTS.index("unwanted")
DETERMINED_EPS = 0.05

H_IDX = np.array([CLASSES.index(c) for c in CLASSES if c in HARMFUL])
B_IDX = CLASSES.index("bulk_unsolicited")
DEP = np.array([i for i in range(len(CLASSES)) if i not in set(H_IDX) | {B_IDX}])   # interest-dependent intents

WANTED_MIN_PRIOR, WANTED_READ = 5, 0.5
UNWANTED_MIN_PRIOR, UNWANTED_READ = 20, 0.02
NEUTRAL_MIN_PRIOR = 5


def _col(df, name, fill):
    if name not in df.columns:
        return np.full(len(df), fill)
    v = df[name]
    return v.fillna(fill).to_numpy() if v.dtype == object or v.isna().any() else v.to_numpy()


def interest_labels(df):
    """One interest per row: 0 wanted, 1 neutral, 2 unwanted, -1 unknown. Public rows are always unknown.

    Wants prov_source (or is_gmail), the rcpt_ columns and the hist_ columns of the curated rows."""
    gmail = (df["is_gmail"].to_numpy().astype(bool) if "is_gmail" in df.columns
             else df["prov_source"].astype(str).str.startswith("gmail").to_numpy())
    b = lambda c: _col(df, c, False).astype(bool)          # noqa: E731
    f = lambda c: _col(df, c, 0.0).astype(np.float64)      # noqa: E731
    prior, read = f("hist_prior_from_sender"), f("hist_prior_read_share")
    wanted = (b("rcpt_replied") | b("rcpt_starred") | (f("rcpt_user_labels") > 0) | b("hist_author_wrote_to_sender")
              | (f("hist_prior_replied_share") > 0) | ((prior >= WANTED_MIN_PRIOR) & (read >= WANTED_READ)))
    unwanted = (b("rcpt_trash") & b("rcpt_unread")) | ((prior >= UNWANTED_MIN_PRIOR) & (read <= UNWANTED_READ))
    neutral = prior >= NEUTRAL_MIN_PRIOR
    out = np.full(len(df), UNKNOWN, dtype=np.int64)
    out[neutral] = INTERESTS.index("neutral")
    out[unwanted] = UNWANTED
    out[wanted] = INTERESTS.index("wanted")
    out[~gmail] = UNKNOWN
    return out


def interest_prior(t, interest, smooth=1.0):
    """Per intent, P(interest | intent) from the rows whose interest is known, weighted by the intent targets t.

    Returns a (len(CLASSES), 3) array. Add-`smooth` smoothing, so an intent never seen with a known interest gets
    the uniform prior. Only the interest-dependent intents' rows are ever used."""
    t, interest = np.asarray(t, dtype=np.float64), np.asarray(interest)
    q = np.full((t.shape[1], len(INTERESTS)), smooth, dtype=np.float64)
    for k in range(len(INTERESTS)):
        q[:, k] += t[interest == k].sum(0)
    return q / q.sum(1, keepdims=True)


def dependent_mass(t):
    return np.asarray(t, dtype=np.float64)[:, DEP].sum(1)


def cost_vectors(t, interest, prior=None, eps=DETERMINED_EPS):
    """The cost of each action for each row, from intent targets t (n, K) and interest (n,) with -1 unknown.

    Returns (costs (n, 5), how (n,)): how is "known" (interest known), "fixed" (interest unknown, interest-dependent
    mass under eps, the small rest costed as neutral), "prior" (interest unknown, costed with prior) or "none"
    (unknown, no prior given; those rows' costs are NaN)."""
    t, interest = np.asarray(t, dtype=np.float64), np.asarray(interest)
    n = len(t)
    base = t[:, H_IDX].sum(1, keepdims=True) * COST[HARMFUL_ROW] + t[:, [B_IDX]] * COST[UNWANTED]
    m = dependent_mass(t)
    known = interest >= 0
    costs = np.full((n, len(ACTIONS)), np.nan)
    how = np.full(n, "none", dtype=object)
    costs[known] = base[known] + m[known, None] * COST[interest[known]]
    how[known] = "known"
    fixed = ~known & (m < eps)
    costs[fixed] = base[fixed] + m[fixed, None] * COST[INTERESTS.index("neutral")]
    how[fixed] = "fixed"
    rest = ~known & ~fixed
    if prior is not None and rest.any():
        row_cost = np.asarray(prior) @ COST[:3]                       # (K, 5): expected cost per intent
        costs[rest] = base[rest] + t[rest][:, DEP] @ row_cost[DEP]
        how[rest] = "prior"
    return costs, how


def expected_cost(p_intent, p_interest):
    """Expected cost of each action from predicted intent (n, K) and predicted interest (n, 3): the policy in code."""
    p_intent, p_interest = np.asarray(p_intent, dtype=np.float64), np.asarray(p_interest, dtype=np.float64)
    base = p_intent[:, H_IDX].sum(1, keepdims=True) * COST[HARMFUL_ROW] + p_intent[:, [B_IDX]] * COST[UNWANTED]
    return base + dependent_mass(p_intent)[:, None] * (p_interest @ COST[:3])


def expected_cost_prior(p_intent, prior):
    """Expected cost of each action from predicted intent alone, interest taken from the per-intent prior: what any
    intent-only model (stage 1, the baselines) can do with the cost table."""
    p_intent = np.asarray(p_intent, dtype=np.float64)
    base = p_intent[:, H_IDX].sum(1, keepdims=True) * COST[HARMFUL_ROW] + p_intent[:, [B_IDX]] * COST[UNWANTED]
    return base + p_intent[:, DEP] @ (np.asarray(prior) @ COST[:3])[DEP]


def policy_in_code(p_intent, p_interest):
    return expected_cost(p_intent, p_interest).argmin(1)


def decision_report(t, interest, actions, prior=None):
    """Scores routing decisions against the truth.

    t: intent targets (n, K), soft or one-hot. interest: (n,) with -1 unknown. actions: (n,) indices into ACTIONS.
    mean_cost is over rows whose cost needs no prior; mean_cost_all adds the prior-costed rows when a prior is given.
    Harmful means the targets' top intent is harmful; wanted means interest is known wanted."""
    t, interest, actions = np.asarray(t, dtype=np.float64), np.asarray(interest), np.asarray(actions)
    costs, how = cost_vectors(t, interest, prior)
    picked = costs[np.arange(len(t)), actions]
    best = np.where(np.isnan(costs), np.inf, costs).min(1)
    best[np.isinf(best)] = np.nan
    sure = (how == "known") | (how == "fixed")
    harmful = np.isin(t.argmax(1), H_IDX)
    wanted = interest == INTERESTS.index("wanted")
    act = lambda *names: np.isin(actions, [ACTIONS.index(x) for x in names])   # noqa: E731

    def share(mask, sel):
        return float(sel[mask].mean()) if mask.any() else None

    r = {"n": int(len(t)), "n_cost_sure": int(sure.sum()), "n_harmful": int(harmful.sum()), "n_wanted": int(wanted.sum()),
         "mean_cost": float(picked[sure].mean()) if sure.any() else None,
         "regret": float((picked - best)[sure].mean()) if sure.any() else None,
         "harmful_in_inbox": share(harmful, act("inbox")),
         "harmful_reaching_user": share(harmful, act("inbox", "promotions")),
         "wanted_blocked": share(wanted, act("quarantine", "block")),
         "wanted_not_inbox": share(wanted, ~act("inbox")),
         "actions": {a: int((actions == i).sum()) for i, a in enumerate(ACTIONS)}}
    if prior is not None:
        ok = ~np.isnan(picked)
        r["mean_cost_all"] = float(picked[ok].mean()) if ok.any() else None
        r["regret_all"] = float((picked - best)[ok].mean()) if ok.any() else None
    for k, name in enumerate(INTERESTS):
        m = interest == k
        r[f"mean_cost_{name}"] = float(picked[m].mean()) if m.any() else None
    m = how == "fixed"
    r["mean_cost_fixed"] = float(picked[m].mean()) if m.any() else None
    return r
