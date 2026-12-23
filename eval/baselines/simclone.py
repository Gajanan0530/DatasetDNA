"""SimClone baseline, reimplemented from the paper (Yang et al., arXiv 2407.12802).

SimClone answers one question for a pair of tables: clone or not. It gives no
direction. The paper's replication package (Zenodo 7613379, CC BY 4.0) is cited,
not copied; its data pickle is not loaded.

Method, as in the paper (Section 4):
- each table is split by column type into a string part and a numeric part;
- for each part, a row-to-row and a column-to-column similarity matrix is built for
  each metric: string part with Jaccard, Simhash, Levenshtein and TextRank; numeric
  part with Jaccard, mean similarity and SD similarity. That is 7 metrics at 2
  levels, 14 matrices;
- each matrix is pooled to one number by "Mean Top-K": the mean of its K = 10
  largest entries (deviation 6 for small matrices); a part missing on either side
  pools to 0;
- a random forest (the paper's best classifier) learns clone or not from the 14
  numbers.

Deviations, logged in D-051, where the paper leaves a gap or the cost is too high:
1. Rows: at most `MAX_ROWS` = 200 per table (paper: 4,000). Rows are picked by a
   salted hash of their content, the 200 smallest, so identical rows are picked in
   both tables (random picks would miss shared rows). Columns: the first 60, as in
   the paper.
2. Simhash and Levenshtein: the paper writes them as normalized distances; here the
   similarity is `1 - distance`. Simhash is 64-bit over the cell values as tokens.
   Levenshtein compares the cells joined by a space, each string cut at
   `MAX_CHARS` = 1,000 characters.
3. TextRank: the paper's keyword step is not specified; the distinct cell values
   are used as the "important words". The overlap is divided by
   `log(1 + |S1|) + log(1 + |S2|)`, because the paper's `log|S|` is 0 for a single
   value.
4. Mean and SD similarity: `1 - |a - b| / |a + b|`; when `a + b == 0`, the
   similarity is 1 if `a == b`, else 0; the population SD is used. Results are
   clipped to [0, 1].
5. Numeric values in Jaccard are compared exactly (as floats); missing cells are
   left out of every metric.
6. Mean Top-K takes ``min(K, smaller side of the matrix)`` entries, so a narrow
   table's column matrix is not pulled down by non-matches (the paper does not
   say what happens with fewer than K entries).

Only the 14 pooled numbers are stored. Raw cells are read in memory from the
cached, license-checked base tables and never written anywhere.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier

MAX_ROWS = 200
MAX_COLS = 60
MAX_CHARS = 1000
TOP_K = 10
SALT = "simclone-rows-v1"
N_TREES = 300

LEVELS = ("row", "col")
STRING_METRICS = ("jaccard", "simhash", "levenshtein", "textrank")
NUMERIC_METRICS = ("jaccard", "mean", "sd")
FEATURE_NAMES: tuple[str, ...] = tuple(
    [f"str_{m}_{lv}" for lv in LEVELS for m in STRING_METRICS]
    + [f"num_{m}_{lv}" for lv in LEVELS for m in NUMERIC_METRICS]
)


# --------------------------------------------------------------------------- tables


def _row_hash(row: tuple[object, ...]) -> int:
    text = "\x1f".join("" if pd.isna(v) else repr(v) for v in row)
    return int.from_bytes(hashlib.sha256((SALT + text).encode()).digest()[:8], "big")


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cap rows and columns, then split into the string part and the numeric part."""
    df = df.iloc[:, :MAX_COLS]
    if len(df) > MAX_ROWS:
        keys = np.array([_row_hash(r) for r in df.itertuples(index=False, name=None)])
        df = df.iloc[np.sort(np.argsort(keys, kind="stable")[:MAX_ROWS])]
    numeric = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    num = df[numeric].astype(np.float64)
    txt = df[[c for c in df.columns if c not in numeric]].astype(object)
    return txt, num


def _string_items(part: pd.DataFrame, level: str) -> list[list[str]]:
    values = part.to_numpy(dtype=object)
    lines = values if level == "row" else values.T
    return [[str(v) for v in line if not pd.isna(v)] for line in lines]


def _numeric_items(part: pd.DataFrame, level: str) -> list[np.ndarray]:
    values = part.to_numpy(dtype=np.float64)
    lines = values if level == "row" else values.T
    return [line[np.isfinite(line)] for line in lines]


# --------------------------------------------------------------------------- metrics


def _incidence(
    a: Sequence[Sequence[object]], b: Sequence[Sequence[object]]
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    vocab: dict[object, int] = {}
    for items in (*a, *b):
        for v in items:
            vocab.setdefault(v, len(vocab))

    def build(lines: Sequence[Sequence[object]]) -> sparse.csr_matrix:
        rows, cols = [], []
        for i, items in enumerate(lines):
            for j in {vocab[v] for v in items}:
                rows.append(i)
                cols.append(j)
        data = np.ones(len(rows), dtype=np.float64)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(lines), max(len(vocab), 1)))

    return build(a), build(b)


def overlap_matrices(
    a: Sequence[Sequence[object]], b: Sequence[Sequence[object]]
) -> tuple[np.ndarray, np.ndarray]:
    """Jaccard and TextRank-style overlap between every line of ``a`` and of ``b``."""
    ma, mb = _incidence(a, b)
    inter = np.asarray((ma @ mb.T).todense(), dtype=np.float64)
    na = np.asarray(ma.sum(axis=1)).ravel()
    nb = np.asarray(mb.sum(axis=1)).ravel()
    union = na[:, None] + nb[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    denom = np.log1p(na)[:, None] + np.log1p(nb)[None, :]
    tr = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
    return jac, tr


def simhash(items: Sequence[str]) -> int:
    """64-bit Simhash of a list of tokens (each token weighted once per occurrence)."""
    counts = np.zeros(64, dtype=np.int64)
    bits = np.arange(64, dtype=np.uint64)
    for tok in items:
        h = np.uint64(int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big"))
        counts += np.where((h >> bits) & np.uint64(1), 1, -1)
    out = 0
    for i in range(64):
        if counts[i] > 0:
            out |= 1 << i
    return out


def simhash_matrix(a: Sequence[Sequence[str]], b: Sequence[Sequence[str]]) -> np.ndarray:
    ha = np.array([simhash(x) for x in a], dtype=np.uint64)
    hb = np.array([simhash(x) for x in b], dtype=np.uint64)
    dist = np.bitwise_count(ha[:, None] ^ hb[None, :]).astype(np.float64)
    return np.asarray(1.0 - dist / 64.0, dtype=np.float64)


def levenshtein_matrix(a: Sequence[Sequence[str]], b: Sequence[Sequence[str]]) -> np.ndarray:
    sa = [" ".join(x)[:MAX_CHARS] for x in a]
    sb = [" ".join(x)[:MAX_CHARS] for x in b]
    dist = np.asarray(cdist(sa, sb, scorer=Levenshtein.distance, dtype=np.int32), dtype=float)
    la = np.array([len(s) for s in sa], dtype=np.float64)
    lb = np.array([len(s) for s in sb], dtype=np.float64)
    total = la[:, None] + lb[None, :]
    return np.where(total > 0, 1.0 - np.divide(dist, np.maximum(total, 1.0)), 1.0)


def ratio_similarity(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """`1 - |x - y| / |x + y|`, broadcast; 1 when both are equal and sum to 0, else 0."""
    s = np.abs(x[:, None] + y[None, :])
    d = np.abs(x[:, None] - y[None, :])
    out = np.where(d == 0, 1.0, 0.0)
    np.divide(d, s, out=d, where=s > 0)
    out = np.where(s > 0, 1.0 - d, out)
    out = np.where(np.isnan(x)[:, None] | np.isnan(y)[None, :], 0.0, out)
    return np.clip(out, 0.0, 1.0)


def _stat(lines: Sequence[np.ndarray], fn: str) -> np.ndarray:
    out = np.full(len(lines), np.nan)
    for i, v in enumerate(lines):
        if v.size:
            out[i] = float(v.mean()) if fn == "mean" else float(v.std())
    return out


def mean_top_k(matrix: np.ndarray, k: int = TOP_K) -> float:
    """The mean of the largest entries of ``matrix``; 0 if it is empty.

    It takes ``min(k, smaller side)`` entries: a small matrix, such as the columns
    of two narrow tables, has fewer than ``k`` meaningful matches, and taking ``k``
    there would mix in non-matches, so two identical 2-column tables would score 0.5.
    """
    if matrix.size == 0:
        return 0.0
    kk = min(k, min(matrix.shape))
    flat = matrix.ravel()
    return float(np.partition(flat, flat.size - kk)[-kk:].mean())


# --------------------------------------------------------------------------- features


def pair_features(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    """The 14 pooled SimClone features of one pair, in `FEATURE_NAMES` order."""
    ta, na = prepare(a)
    tb, nb = prepare(b)
    out = dict.fromkeys(FEATURE_NAMES, 0.0)
    for lv in LEVELS:
        if ta.shape[1] and tb.shape[1] and len(ta) and len(tb):
            sa, sb = _string_items(ta, lv), _string_items(tb, lv)
            jac, tr = overlap_matrices(sa, sb)
            out[f"str_jaccard_{lv}"] = mean_top_k(jac)
            out[f"str_textrank_{lv}"] = mean_top_k(tr)
            out[f"str_simhash_{lv}"] = mean_top_k(simhash_matrix(sa, sb))
            out[f"str_levenshtein_{lv}"] = mean_top_k(levenshtein_matrix(sa, sb))
        if na.shape[1] and nb.shape[1] and len(na) and len(nb):
            xa, xb = _numeric_items(na, lv), _numeric_items(nb, lv)
            jac, _ = overlap_matrices([v.tolist() for v in xa], [v.tolist() for v in xb])
            out[f"num_jaccard_{lv}"] = mean_top_k(jac)
            for fn in ("mean", "sd"):
                out[f"num_{fn}_{lv}"] = mean_top_k(ratio_similarity(_stat(xa, fn), _stat(xb, fn)))
    for k, v in out.items():
        if not math.isfinite(v):
            raise ValueError(f"{k} is not finite")
    return out


# --------------------------------------------------------------------------- model


def make_classifier(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=1)


def fit_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, seed: int
) -> np.ndarray:
    """Chance of "clone" (here: related) for each test row."""
    clf = make_classifier(seed).fit(x_train, y_train.astype(int))
    proba = clf.predict_proba(x_test)
    return np.asarray(proba[:, list(clf.classes_).index(1)], dtype=np.float64)
