"""Turn curated rows into a model's input matrix, for the classical baselines.

What a model may see is decided here, once, for every baseline:

- inputs:    who_, path_, bulk_, att_, links_, form_, present_, hist_ columns, plus subject and body text
- never:     prov_ (provenance and source), rcpt_ (the recipient's own actions, which are labels),
             heldback_ (authentication, held back for now), cluster_, exact_, label_, split

Inside the input groups, raw identities are dropped as well (hashed addresses, the origin IP, the HELO name,
attachment hashes): a tree can memorise those, and none of them generalise to new mail.

The fitted Featurizer turns any curated frame into one sparse float32 matrix: numeric and true/false
columns as they are, with a real 0 stored and missing left out (numeric_block), categorical and list columns as bag-of-token counts, and the
text as TF-IDF word 1-2 grams. It is fitted on the train split only.

Source-blind mode (blind=True) is for the held-out-by-source runs. The XGBoost source model named the corpus
family 98.6% of the time from these inputs, so an intent model can score well by recognising the dataset
instead of reading the email. Blind mode takes away what tells the source apart, in three steps:

1. Groups that are artefacts of how a corpus was collected are dropped outright: present_ (which header
   groups survived a corpus's anonymisation) and hist_ (only the author's Gmail has a recipient). So are
   identities that name a sender or its infrastructure (BLIND_NEVER).
2. The text is scrubbed (scrub_text): years, other numbers, addresses, links and long hex runs become
   placeholder words, so "2008" or an Enron extension number can't name the corpus.
3. Every remaining column and term is scored twice on train: how much it says about the corpus family once
   the intent is known, I(feature; family | intent), and how much it says about the intent, I(feature;
   intent), both in bits. Within one intent the family should not matter, so family information there is a
   source tell. A feature is dropped when it says more about the corpus than about the intent
   (cmi > blind_ratio x mi) and the corpus part is above blind_floor bits; the dropped ones are listed in
   .dropped. On the 27 Nov 2026 train split this drops the header artefacts (whether a Received path or a
   Message-ID survived, time zones, hop counts), Enron's office words (ect, hou, vince) and the R-help list
   footer (ethz, mailman), and keeps password, verify, unsubscribe and the link count.
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

INPUT_PREFIXES = ("who_", "path_", "bulk_", "att_", "links_", "form_", "present_", "hist_")
NEVER = {"who_from_address", "who_to_addresses", "path_origin_ip", "path_origin_helo_domain", "att_sha256_16"}
TEXT_CHARS = 6000

PRESENCE_ONLY = "presence"     # shortcut test: which groups a row has, nothing else
BLIND_PREFIXES = ("present_", "hist_")
BLIND_NEVER = {"who_from_domain", "who_from_domain_rank", "bulk_esp", "bulk_mailer", "links_domains",
               "path_origin_asn", "path_origin_asn_org", "path_origin_country"}
BLIND_RATIO = 1.0              # drop when family information within an intent exceeds this x intent information
BLIND_FLOOR = 0.0005           # ...and is above this many bits, so rare harmless terms aren't dropped on noise

_SCRUB = [(re.compile(r"(?i)\b(?:https?://|www\.)\S+"), " urlx "),
          (re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), " emailx "),
          (re.compile(r"(?i)\b[0-9a-f]{12,}\b"), " hexx "),
          (re.compile(r"\b(?:19|20)\d\d\b"), " yearx "),
          (re.compile(r"\d+"), " numx ")]


def scrub_text(t):
    """Years, numbers, addresses, links and hex ids as placeholder words, so dates and ids can't name a corpus."""
    for rx, rep in _SCRUB:
        t = rx.sub(rep, t)
    return t


def input_columns(columns, inputs="all", blind=False):
    if inputs == PRESENCE_ONLY:
        return [c for c in columns if c.startswith("present_")]
    cols = [c for c in columns if c.startswith(INPUT_PREFIXES) and c not in NEVER]
    if blind:
        cols = [c for c in cols if not c.startswith(BLIND_PREFIXES) and c not in BLIND_NEVER]
    return cols


def text_of(df, blind=False):
    subj = df.get("msg_subject", pd.Series("", index=df.index)).fillna("")
    body = df.get("msg_body", pd.Series("", index=df.index)).fillna("").str.slice(0, TEXT_CHARS)
    text = (subj + "\n" + body).tolist()
    return [scrub_text(t) for t in text] if blind else text


def conditional_mi(X, family, intent):
    """I(column; family | intent) in bits for every column of a sparse matrix, each column read as stored or not.

    Stored-or-not is the right reading here: for text and tokens it is the term being there, and for the
    numeric block every non-missing value is stored, so those columns are binned before they get here.
    """
    X = sp.csr_matrix(X)
    X.data[:] = 1
    fams = np.unique(family)
    out = np.zeros(X.shape[1])
    n = len(family)
    for y in np.unique(intent):
        m = intent == y
        ny = m.sum()
        if ny < 2:
            continue
        F = sp.csr_matrix((np.ones(ny), (np.arange(ny), np.searchsorted(fams, family[m]))), shape=(ny, len(fams)))
        on = np.asarray((X[m].T @ F).todense())            # columns x families, rows where the column is stored
        tot = np.asarray(F.sum(0)).ravel()                  # rows per family
        off = tot[None, :] - on
        out += (ny / n) * (_mi_table(on, ny, tot) + _mi_table(off, ny, tot))
    return out


def _mi_table(cnt, ny, tot):
    """One half (stored or not) of the mutual information sum, vectorised over columns."""
    px = cnt.sum(1, keepdims=True) / ny
    pxf = cnt / ny
    pf = tot[None, :] / ny
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(pxf > 0, pxf * np.log2(pxf / (px * pf)), 0.0)
    return t.sum(1)


def _bins(num, edges=None, q=8):
    """Numeric columns as one indicator per quantile bin (missing gets none), for the information score."""
    arr = num.astype("float32").to_numpy(dtype=np.float32, na_value=np.nan)
    if edges is None:
        edges = [np.unique(np.nanquantile(a, np.linspace(0, 1, q + 1)[1:-1])) if np.isfinite(a).any() else np.array([])
                 for a in arr.T]
    blocks, owner = [], []
    for j, (a, e) in enumerate(zip(arr.T, edges)):
        b = np.searchsorted(e, a, side="right")
        ok = ~np.isnan(a)
        k = len(e) + 1
        blocks.append(sp.csr_matrix((np.ones(ok.sum()), (np.flatnonzero(ok), b[ok])), shape=(len(a), k)))
        owner += [j] * k
    return (sp.hstack(blocks, format="csr") if blocks else sp.csr_matrix((len(arr), 0))), np.array(owner, dtype=int), edges


def _tokens(df, cols):
    """One string of tokens per row, 'column=value' for every categorical value and list item."""
    out = [[] for _ in range(len(df))]
    for c in cols:
        for i, v in enumerate(df[c].tolist()):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            items = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
            for it in items:
                if it is None or it == "":
                    continue
                out[i].append(f"{c}={str(it).lower().replace(' ', '_')[:60]}")
    return [" ".join(t) for t in out]


def numeric_block(num):
    """Numeric and true/false columns as a sparse block where a real 0 is stored and only missing is absent.

    XGBoost treats any entry a sparse matrix doesn't store as missing. scipy.sparse.csr_matrix(dense) drops
    zeros and keeps NaN, which made "0 links" and "no link data" the same to the model (found 25 Nov 2026).
    Here every non-NaN value, zeros included, is stored explicitly, and NaN is left out.
    """
    arr = num.astype("float32").to_numpy(dtype=np.float32, na_value=np.nan)
    keep = ~np.isnan(arr)
    rows, cols = np.nonzero(keep)
    m = sp.csr_matrix((arr[rows, cols], (rows, cols)), shape=arr.shape, dtype=np.float32)
    return m


class Featurizer:
    def __init__(self, inputs="all", text=True, text_features=50000, min_df=5, blind=False, blind_ratio=BLIND_RATIO,
                 blind_floor=BLIND_FLOOR):
        self.inputs, self.text, self.text_features, self.min_df = inputs, text and inputs != PRESENCE_ONLY, text_features, min_df
        self.blind, self.blind_ratio, self.blind_floor = blind and inputs != PRESENCE_ONLY, blind_ratio, blind_floor
        self.keep, self.dropped = None, []

    def fit(self, df):
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        cols = input_columns(df.columns, self.inputs, self.blind)
        self.numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])]
        self.categorical = [c for c in cols if c not in self.numeric]
        self.tok = None
        if self.categorical:
            self.tok = CountVectorizer(token_pattern=r"\S+", lowercase=False, min_df=self.min_df, binary=True, dtype=np.float32)
            self.tok.fit(_tokens(df, self.categorical))
        self.tfidf = None
        if self.text:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, max_features=self.text_features,
                                         sublinear_tf=True, dtype=np.float32, strip_accents="unicode")
            self.tfidf.fit(text_of(df, self.blind))
        if self.blind:
            self.keep = self._cmi_mask(df)
        return self

    def _cmi_mask(self, df):
        """Columns to keep: those that say no more about the corpus (within an intent) than about the intent.

        A numeric column is scored as the sum over its quantile bins, for both scores alike.
        """
        family = df.prov_family.fillna("unknown").astype(str).to_numpy()
        intent = df.label_intent.astype(str).to_numpy()
        none = np.zeros(len(df), dtype="<U1")             # conditioning on nothing gives plain mutual information
        B, owner, _ = _bins(df[self.numeric])
        k = len(self.numeric)
        rest = [p for p in self._parts(df)[1:]]
        R = sp.hstack(rest, format="csr") if rest else None
        score = lambda target, cond: np.concatenate([  # noqa: E731
            np.bincount(owner, weights=conditional_mi(B, target, cond), minlength=k),
            conditional_mi(R, target, cond) if R is not None else np.zeros(0)])
        self.cmi, self.mi = score(family, intent), score(intent, none)
        keep = ~((self.cmi > self.blind_ratio * self.mi) & (self.cmi > self.blind_floor))
        names = self._all_names()
        order = np.argsort(-self.cmi)
        self.dropped = [(names[j], round(float(self.cmi[j]), 4)) for j in order if not keep[j]]
        return np.flatnonzero(keep)

    def _parts(self, df):
        parts = [numeric_block(df[self.numeric])]
        if self.tok is not None:
            parts.append(self.tok.transform(_tokens(df, self.categorical)))
        if self.tfidf is not None:
            parts.append(self.tfidf.transform(text_of(df, self.blind)))
        return parts

    def transform(self, df):
        X = sp.hstack(self._parts(df), format="csr", dtype=np.float32)
        return X[:, self.keep] if self.keep is not None else X

    def _all_names(self):
        n = list(self.numeric)
        if self.tok is not None:
            n += [f"tok:{t}" for t in self.tok.get_feature_names_out()]
        if self.tfidf is not None:
            n += [f"text:{t}" for t in self.tfidf.get_feature_names_out()]
        return n

    def names(self):
        n = self._all_names()
        return [n[j] for j in self.keep] if self.keep is not None else n
