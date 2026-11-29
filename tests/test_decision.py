import numpy as np
import pandas as pd

from mailrow import decision as D
from mailrow.baseline import CLASSES
from mailrow.label import HARMFUL


def onehot(name):
    t = np.zeros(len(CLASSES))
    t[CLASSES.index(name)] = 1
    return t


def test_lists_match_label_module():
    assert D.CLASSES == CLASSES and D.HARMFUL == HARMFUL


def _rows(**cols):
    n = len(next(iter(cols.values())))
    base = {"prov_source": ["gmail_a"] * n, "rcpt_replied": [False] * n, "rcpt_starred": [False] * n,
            "rcpt_user_labels": [0.0] * n, "rcpt_trash": [False] * n, "rcpt_unread": [True] * n,
            "hist_author_wrote_to_sender": [False] * n, "hist_prior_replied_share": [0.0] * n,
            "hist_prior_from_sender": [0] * n, "hist_prior_read_share": [0.0] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_interest_rules():
    W, N, U, X = 0, 1, 2, -1
    df = _rows(
        prov_source=["gmail_a"] * 9 + ["enron"],
        rcpt_replied=[True, False, False, False, False, False, False, False, False, True],
        rcpt_starred=[False, True] + [False] * 8,
        rcpt_user_labels=[0, 0, 2.0] + [0] * 7,
        hist_author_wrote_to_sender=[False] * 3 + [True] + [False] * 6,
        hist_prior_from_sender=[0, 0, 0, 0, 30, 30, 8, 3, 30, 0],
        hist_prior_read_share=[0, 0, 0, 0, 0.6, 0.01, 0.1, 0.0, 0.3, 0],
        rcpt_trash=[False] * 7 + [True, False, False])
    assert D.interest_labels(df).tolist() == [W, W, W, W, W, U, N, U, N, X]


def test_wanted_beats_unwanted_and_first_contact_is_unknown():
    df = _rows(hist_prior_from_sender=[40, 0, 4], hist_prior_read_share=[0.0, 0.0, 0.0],
               hist_prior_replied_share=[0.1, 0.0, 0.0])
    assert D.interest_labels(df).tolist() == [0, -1, -1]


def test_cost_rows_follow_the_table():
    t = np.stack([onehot("credential_phishing"), onehot("bulk_unsolicited"), onehot("marketing"), onehot("marketing")])
    c, how = D.cost_vectors(t, np.array([0, 0, 0, 2]))
    assert c[0].tolist() == [15, 10, 3, 0, 0]       # harmful whatever the interest
    assert c[1].tolist() == [2, 0, 1, 2, 4]         # bulk unsolicited takes the unwanted row
    assert c[2].tolist() == [0, 2, 3, 8, 20]        # wanted marketing
    assert c[3].tolist() == [2, 0, 1, 2, 4]
    assert list(how) == ["known"] * 4


def test_soft_targets_mix_rows():
    t = 0.5 * onehot("credential_phishing") + 0.5 * onehot("personal_or_work")
    c, _ = D.cost_vectors(t[None], np.array([1]))
    assert np.allclose(c[0], 0.5 * D.COST[3] + 0.5 * D.COST[1])


def test_unknown_interest_fixed_prior_or_none():
    t = np.stack([0.97 * onehot("credential_phishing") + 0.03 * onehot("marketing"), onehot("marketing")])
    c, how = D.cost_vectors(t, np.array([-1, -1]))
    assert list(how) == ["fixed", "none"] and np.isnan(c[1]).all() and np.isfinite(c[0]).all()
    prior = np.tile([0.0, 0.0, 1.0], (len(CLASSES), 1))
    c, how = D.cost_vectors(t, np.array([-1, -1]), prior)
    assert how[1] == "prior" and c[1].tolist() == [2, 0, 1, 2, 4]


def test_interest_prior_counts_known_rows_only():
    t = np.stack([onehot("marketing")] * 3 + [onehot("personal_or_work")])
    q = D.interest_prior(t, np.array([2, 2, -1, 0]), smooth=0)
    assert q[CLASSES.index("marketing")].tolist() == [0, 0, 1] and q[CLASSES.index("personal_or_work")].tolist() == [1, 0, 0]
    q = D.interest_prior(t, np.array([2, 2, -1, 0]))
    assert np.allclose(q[CLASSES.index("extortion")], 1 / 3)


def test_policy_in_code_picks_cheapest():
    p = np.stack([onehot("credential_phishing"), onehot("personal_or_work"), onehot("marketing")])
    q = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1.0]])
    assert [D.ACTIONS[a] for a in D.policy_in_code(p, q)] == ["quarantine", "inbox", "promotions"]
    # an uncertain email: 30% phishing is enough to warn rather than deliver
    p2 = (0.3 * onehot("credential_phishing") + 0.7 * onehot("personal_or_work"))[None]
    assert D.ACTIONS[D.policy_in_code(p2, np.array([[1.0, 0, 0]]))[0]] == "warn"


def test_decision_report():
    t = np.stack([onehot("credential_phishing"), onehot("personal_or_work"), onehot("marketing")])
    r = D.decision_report(t, np.array([-1, 0, -1]), np.array([0, 4, 1]))
    assert r["n_cost_sure"] == 2 and r["mean_cost"] == (15 + 20) / 2
    assert r["harmful_in_inbox"] == 1.0 and r["wanted_blocked"] == 1.0
    assert r["actions"]["inbox"] == 1 and "mean_cost_all" not in r
    r = D.decision_report(t, np.array([-1, 0, -1]), np.array([3, 0, 1]), prior=np.tile([0, 0, 1.0], (len(CLASSES), 1)))
    assert r["mean_cost"] == 0 and r["mean_cost_all"] == 0 and r["regret_all"] == 0 and r["harmful_in_inbox"] == 0


def test_expected_cost_prior_matches_cost_vectors_with_prior():
    rng = np.random.default_rng(0)
    t = rng.dirichlet(np.ones(len(CLASSES)), size=20)
    prior = rng.dirichlet(np.ones(3), size=len(CLASSES))
    c, how = D.cost_vectors(t, np.full(20, -1), prior, eps=0)
    assert (how == "prior").all() and np.allclose(c, D.expected_cost_prior(t, prior))
    # with interest known for sure, expected_cost and cost_vectors agree
    q = np.eye(3)[rng.integers(0, 3, 20)]
    c2, _ = D.cost_vectors(t, q.argmax(1))
    assert np.allclose(c2, D.expected_cost(t, q))
