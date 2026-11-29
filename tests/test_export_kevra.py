import numpy as np

from mailrow.baseline import CLASSES
from scripts.kaggle.export_kevra import history_text, targets


def test_history_public_and_missing():
    assert history_text({"present_recipient": False}) == "not available"
    assert history_text({"present_recipient": True, "hist_prior_from_sender": None}) == "not available"


def test_history_first_contact_and_known_sender():
    first = history_text({"present_recipient": True, "hist_prior_from_sender": 0, "hist_prior_from_domain": 3,
                          "hist_author_wrote_to_sender": False})
    assert first.startswith("first email from this sender") and "3 earlier from its domain" in first and first.endswith("no")
    known = history_text({"present_recipient": True, "hist_prior_from_sender": 12, "hist_prior_from_domain": 40,
                          "hist_prior_read_share": 0.5, "hist_prior_replied_share": 0.25, "hist_prior_spam_share": 0.0,
                          "hist_author_wrote_to_sender": True})
    assert "12 earlier emails" in known and "read 50%" in known and "replied to 25%" in known and known.endswith("yes")


def test_targets_drop_unclear_and_renormalise():
    r = {"label_source": "clef", "label_intent": "marketing", "label_p_marketing": 0.6, "label_p_bulk_unsolicited": 0.2,
         "label_p_unclear": 0.2}
    t = targets(r)
    assert np.isclose(t.sum(), 1) and np.isclose(t[CLASSES.index("marketing")], 0.75)


def test_targets_rule_rows_one_hot():
    t = targets({"label_source": "rule_conversation", "label_intent": "personal_or_work", "label_p_marketing": float("nan")})
    assert t[CLASSES.index("personal_or_work")] == 1 and t.sum() == 1
