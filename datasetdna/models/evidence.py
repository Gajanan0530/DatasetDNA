"""Evidence text for one predicted link, from SHAP values of the owner's models.

SHAP values say how much each feature pushed one prediction up or down. They come
from XGBoost's built-in TreeSHAP (`pred_contribs=True`): exact SHAP values for tree
models, so the `shap` package and its compiled dependencies are not needed (D-046).

Both models score a pair in both orders and combine the two (loops 9 and 10), so the
evidence does the same:
- "related": the SHAP values of the edge model's UNRELATED score, for the pair as
  given and for the swapped pair, mapped back to the original feature names and
  averaged, then negated. A positive value is a reason the pair looks related.
- "direction": the direction model's SHAP values for "A is the parent" on the pair
  as given, minus those on the swapped pair (mapped back). A positive value is a
  reason A looks like the parent; a negative one, a reason B does.
Values are on the log-odds scale, before calibration, so they rank the reasons; they
are not probabilities.

Privacy: a reason quotes one aggregate feature value (a share, a ratio, a count of
rows or columns), never a cell value. The text names tables only as "A" and "B";
callers may swap in hub titles, which are metadata.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from xgboost import DMatrix
from xgboost.sklearn import XGBClassifier

from datasetdna.features.pair_features import FEATURE_GROUPS, FEATURE_NAMES
from datasetdna.models import train as tr
from datasetdna.models.relation import EDGE_TYPES, LABELS

TOP_K = 3
UNRELATED = EDGE_TYPES.index("UNRELATED")


# --------------------------------------------------------------------------- swap map


def swap_source() -> np.ndarray:
    """For each column j of a swapped row, the original column it came from.

    Swapping A and B turns ``ab_x`` into ``ba_x`` and back; ``diff_x`` changes sign
    but stays itself; symmetric features stay themselves.
    """
    index = {n: i for i, n in enumerate(FEATURE_NAMES)}
    out = []
    for name in FEATURE_NAMES:
        if name.startswith("ab_"):
            out.append(index["ba_" + name[3:]])
        elif name.startswith("ba_"):
            out.append(index["ab_" + name[3:]])
        else:
            out.append(index[name])
    return np.array(out, dtype=np.intp)


def _swap(x: np.ndarray) -> np.ndarray:
    src = swap_source()
    sign = np.array([-1.0 if n.startswith("diff_") else 1.0 for n in FEATURE_NAMES])
    return np.asarray(x[:, src] * sign, dtype=np.float64)


def _map_back(phi_swapped: np.ndarray) -> np.ndarray:
    """Re-index SHAP values of a swapped row onto the original feature names."""
    out = np.zeros_like(phi_swapped)
    out[:, swap_source()] = phi_swapped  # the swap is a permutation, so no clashes
    return out


# --------------------------------------------------------------------------- SHAP


def _contribs(model: XGBClassifier, x: np.ndarray) -> np.ndarray:
    """TreeSHAP values without the bias column: (n, F) or (n, K, F) for K classes."""
    raw = np.asarray(model.get_booster().predict(DMatrix(x), pred_contribs=True))
    return raw[..., :-1]


def _xgb(obj: object, attr: str) -> XGBClassifier:
    model = getattr(obj, attr, None)
    if not isinstance(model, XGBClassifier):
        raise TypeError(f"{type(obj).__name__}.{attr} is not a fitted XGBClassifier")
    return model


def related_shap(bundle: tr.Bundle, x: np.ndarray) -> np.ndarray:
    """(n, F) reasons for "related" (positive) vs "unrelated" (negative)."""
    model = _xgb(bundle.relation, "_edge_model")
    given = _contribs(model, x)[:, UNRELATED, :]
    swapped = _map_back(_contribs(model, _swap(x))[:, UNRELATED, :])
    return np.asarray(-(given + swapped) / 2, dtype=np.float64)


def direction_shap(bundle: tr.Bundle, x: np.ndarray) -> np.ndarray:
    """(n, F) reasons for "A is the parent" (positive) vs "B is the parent" (negative)."""
    model = _xgb(bundle.direction, "_model")
    given = _contribs(model, x)
    swapped = _map_back(_contribs(model, _swap(x)))
    return np.asarray(given - swapped, dtype=np.float64)


# --------------------------------------------------------------------------- words

_TEMPLATES: Mapping[str, str] = {
    "containment_wmean": "{C}'s values are found in the matching columns of {P} "
    "(weighted mean containment {v:.0%})",
    "containment_min": "the least-contained matched column of {C} is {v:.0%} inside {P}",
    "containment_max": "the best-contained matched column of {C} is {v:.0%} inside {P}",
    "value_cover": "{v:.0%} of {C}'s columns (weighted) keep {P}'s values exactly, "
    "rounded or binned",
    "share_exact": "{v:.0%} of {C}'s columns (weighted) match {P}'s columns exactly",
    "share_rounded": "{v:.0%} of {C}'s columns (weighted) look like rounded columns of {P}",
    "share_binned": "{v:.0%} of {C}'s columns (weighted) look like binned columns of {P}",
    "share_recoded": "{v:.0%} of {C}'s columns (weighted) look like recoded columns of {P}",
    "share_scaled": "{v:.0%} of {C}'s columns (weighted) look like rescaled columns of {P}",
    "share_new": "{v:.0%} of {C}'s columns (weighted) have no counterpart in {P}",
    "share_dropped": "{v:.0%} of {P}'s columns (weighted) are missing from {C}",
    "score_wmean": "matched columns of {C} and {P} have a mean match score of {v:.2f}",
    "row_containment": "an estimated {v:.0%} of {C}'s rows also appear in {P}",
    "row_ratio": "{C} has {v:.2f} times as many rows as {P}",
    "col_ratio": "{C} has {v:.2f} times as many columns as {P}",
    "distinct_ratio_wmean": "{C}'s matched columns have {v:.2f} times as many distinct "
    "values as {P}'s",
    "null_gap_wmean": "{C}'s matched columns have {v:+.0%} more missing values than {P}'s",
    "decimal_loss_wmean": "{C}'s matched columns keep {v:.1f} fewer decimals than {P}'s",
    "name_match": "{v:.0%} of matched column pairs keep the same name from {P} to {C}",
}
_SYMMETRIC_TEMPLATES: Mapping[str, str] = {
    "log_rows_min": "the smaller table has about {n:,} rows",
    "log_rows_max": "the larger table has about {n:,} rows",
    "n_cols_min": "the narrower table has {n:,} columns",
    "n_cols_max": "the wider table has {n:,} columns",
    "name_jaccard": "{v:.0%} of column names are shared by the two tables",
}
_DIFF_WORDS: Mapping[str, str] = {
    "containment_wmean": "value containment",
    "value_cover": "value cover",
    "share_new": "share of new columns",
    "share_dropped": "share of dropped columns",
    "row_containment": "row containment",
    "row_ratio": "row ratio",
    "distinct_ratio_wmean": "distinct-value ratio",
    "decimal_loss_wmean": "decimal loss",
}


def describe(name: str, value: float) -> str:
    """One plain sentence for a feature and its (aggregate) value."""
    if math.isnan(value):
        return f"{name} could not be measured for this pair"
    if name.startswith(("ab_", "ba_")):
        parent, child = ("A", "B") if name.startswith("ab_") else ("B", "A")
        text = _TEMPLATES[name[3:]].format(P=parent, C=child, v=value)
        return f"if {parent} is the parent: {text}"
    if name.startswith("diff_"):
        words = _DIFF_WORDS[name[5:]]
        return f"the {words} differs by {value:+.2f} between reading A as parent and B as parent"
    if name.startswith("log_rows"):
        return _SYMMETRIC_TEMPLATES[name].format(n=round(math.expm1(value)))
    if name.startswith("n_cols"):
        return _SYMMETRIC_TEMPLATES[name].format(n=round(value))
    return _SYMMETRIC_TEMPLATES[name].format(v=value)


@dataclass(frozen=True)
class Reason:
    feature: str
    group: str
    value: float | None
    shap: float
    text: str


def top_reasons(phi: np.ndarray, x: np.ndarray, *, sign: int, k: int = TOP_K) -> list[Reason]:
    """The ``k`` features pushing hardest in direction ``sign`` (+1 or -1)."""
    order = np.argsort(-sign * phi, kind="stable")
    out: list[Reason] = []
    for j in order[:k]:
        if sign * phi[j] <= 0:
            break
        v = float(x[j])
        out.append(
            Reason(
                feature=FEATURE_NAMES[j],
                group=FEATURE_GROUPS[FEATURE_NAMES[j]],
                value=None if math.isnan(v) else round(v, 4),
                shap=round(float(phi[j]), 4),
                text=describe(FEATURE_NAMES[j], v),
            )
        )
    return out


@dataclass(frozen=True)
class Evidence:
    p_related: float
    edge_type: str
    p_edge: dict[str, float]
    labels: dict[str, float]
    p_a_is_parent: float
    direction: str
    threshold: float
    related_for: list[Reason] = field(default_factory=list)
    related_against: list[Reason] = field(default_factory=list)
    direction_for: list[Reason] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pct(p: float) -> str:
    """A chance in words; never claims certainty ("100%") or impossibility ("0%")."""
    if p >= 0.995:
        return "over 99%"
    if p < 0.005:
        return "under 1%"
    return f"{p:.0%}"


def _summary(e: Evidence) -> str:
    lines = [f"Related with calibrated confidence {pct(e.p_related)} (most likely {e.edge_type})."]
    if e.related_for:
        lines.append("Why it looks related: " + "; ".join(r.text for r in e.related_for) + ".")
    if e.related_against:
        lines.append("What argues against: " + "; ".join(r.text for r in e.related_against) + ".")
    if e.edge_type != "PARENT_OF":
        return " ".join(lines)  # direction and change labels only describe parent-child links
    if e.direction == "UNDETERMINED":
        p = max(e.p_a_is_parent, 1 - e.p_a_is_parent)
        lines.append(
            f"Direction not decided: confidence {pct(p)} is below the threshold {e.threshold:.0%}."
        )
    else:
        who, p = (
            ("A", e.p_a_is_parent) if e.direction == "A_IS_PARENT" else ("B", 1 - e.p_a_is_parent)
        )
        lines.append(f"{who} looks like the parent ({pct(p)}).")
        if e.direction_for:
            lines.append("Why this direction: " + "; ".join(r.text for r in e.direction_for) + ".")
    if e.labels:
        top = ", ".join(f"{k} {pct(v)}" for k, v in e.labels.items())
        lines.append(f"Likely changes from parent to child: {top}.")
    return " ".join(lines)


def explain(
    bundle: tr.Bundle, features: np.ndarray, *, k: int = TOP_K, label_min: float = 0.5
) -> list[Evidence]:
    """Evidence for every row of ``features`` (shape (n, F), FEATURE_NAMES order)."""
    x = np.atleast_2d(np.asarray(features, dtype=np.float64))
    pred = tr.predict(bundle, x)
    phi_rel = related_shap(bundle, x)
    phi_dir = direction_shap(bundle, x)
    out: list[Evidence] = []
    for i in range(x.shape[0]):
        direction = pred.direction[i]
        sign = -1 if direction == "B_IS_PARENT" else 1
        labels = {
            name: round(float(pred.p_labels[i, j]), 4)
            for j, name in enumerate(LABELS)
            if pred.p_labels[i, j] >= label_min
        }
        e = Evidence(
            p_related=round(float(pred.p_related[i]), 4),
            edge_type=EDGE_TYPES[int(np.argmax(pred.p_edge[i]))],
            p_edge={t: round(float(pred.p_edge[i, c]), 4) for c, t in enumerate(EDGE_TYPES)},
            labels=dict(sorted(labels.items(), key=lambda kv: -kv[1])),
            p_a_is_parent=round(float(pred.p_direction[i]), 4),
            direction=direction,
            threshold=bundle.threshold,
            related_for=top_reasons(phi_rel[i], x[i], sign=1, k=k),
            related_against=top_reasons(phi_rel[i], x[i], sign=-1, k=k),
            direction_for=[]
            if direction == "UNDETERMINED"
            else top_reasons(phi_dir[i], x[i], sign=sign, k=k),
        )
        out.append(replace(e, summary=_summary(e)))
    return out


def explain_texts(evidence: Sequence[Evidence]) -> list[str]:
    return [e.summary for e in evidence]
