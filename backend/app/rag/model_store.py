"""Lightweight, dependency-free predictive models for tabular uploads.

Deliberately NOT scikit-learn/pandas, for the same reason
rag/structured_store.py's SQL layer is stdlib-only: this app targets
Termux/Android, where scikit-learn's compiled dependency chain (scipy,
joblib -- no prebuilt Android wheel) isn't a safe bet. numpy is already a
hard dependency (see rag/embeddings.py's fallback path and
rag/vector_store.py's matrix search), so these models are built on numpy
alone: closed-form ridge regression for numeric targets, logistic
regression (batch gradient descent) for two-class targets.

There is a second, more important reason to use a linear/logistic model
here specifically, rather than something stronger like a random forest:
a linear model's output is an exact sum of per-feature contributions (a
dot product), so "how much did each feature contribute to this
prediction" is arithmetic, not an estimate. A random forest's
explanation needs an approximation like SHAP -- one more thing to trust
the model's own honesty about. This trades away some accuracy on
nonlinear relationships for the same guarantee the rest of this pipeline
insists on elsewhere: agents/structured_query.py computes aggregates by
executing real SQL instead of asking an LLM to eyeball retrieved rows,
for exactly the same reason -- a number handed to the grounding critic
needs to be an actual computed number, not a plausible-sounding one.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import re
import threading

import numpy as np

_RIDGE_LAMBDA = 1e-2
_LOGISTIC_LR = 0.5
_LOGISTIC_ITERS = 800
_LOGISTIC_L2 = 1e-2


class ModelTrainingError(ValueError):
    """Raised when the rows/target given can't be fit at all (e.g. a
    target with more than two distinct non-numeric classes, or a target
    that's constant). Callers (agents/predict_agent.py) treat this the
    same way every other agent treats a provider hiccup: fail closed,
    surface a plain explanation, never guess."""


@dataclass
class TrainedModel:
    table: str
    target_column: str
    kind: str  # "regression" | "classification"
    feature_names: list[str]  # post-encoding, one entry per weight
    weights: np.ndarray
    bias: float
    # For decoding a raw input dict into the same feature space:
    numeric_columns: list[str]
    numeric_means: dict[str, float]
    numeric_stds: dict[str, float]
    categorical_columns: list[str]
    categorical_categories: dict[str, list[str]]
    positive_class: str | None  # classification only: which raw label is "1"
    negative_class: str | None
    train_row_count: int
    metric_name: str  # "r2" | "accuracy"
    metric_value: float
    # Classification only: accuracy of always guessing the majority class.
    # An "accuracy" of 0.80 means very little when 80% of rows are one class.
    baseline_accuracy: float | None = None
    # Columns deliberately left out of the feature set (row ids, free-text
    # columns with a unique value per row) -- they carry no signal and a
    # numeric id column in particular gets a meaningless weight.
    ignored_columns: list[str] = field(default_factory=list)


@dataclass
class PredictionExplanation:
    prediction: float | str
    probability: float | None  # classification only
    baseline: float  # model output (pre-link) with every feature at 0 contribution
    full_output: float  # model output (pre-link) with the actual input
    contributions: dict[str, float]  # feature_name -> exact contribution, sums to (full_output - baseline)
    assumed_features: list[str]  # requested features not supplied in the input, filled from training data
    unseen_categories: dict[str, str]  # categorical features whose input value was never seen in training


_IDENTIFIER_NAMES = {"id", "index", "rownumber", "row_number", "rowid", "row_id", "unnamed_0", "unnamed"}
_POSITIVE_LABELS = {"1", "true", "yes", "y", "t", "positive", "pos"}
# Words that name the *event* being predicted when the label isn't 1/yes/true
# (e.g. a "Status" column holding "Churned" / "Retained").
_EVENT_HINTS = ("churn", "cancel", "attrit", "exit", "left", "leav", "default", "fraud", "lost", "positive")
_MAX_CATEGORIES = 50


def _name_tokens(name: str) -> list[str]:
    """'CustomerID' / 'customer_id' / 'Customer ID' -> ['customer', 'id']."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _to_float(raw) -> float | None:
    """Tolerant numeric coercion for *user-supplied* input values.

    The parser (an LLM, or the regex fallback in predict_agent.py) can hand
    back "43,000", "$43000", "39 years" or "12%". The old code called
    float() directly, so a single such value raised ValueError out of
    explain() and killed the whole turn instead of being treated as "no
    usable value given".
    """
    if raw is None:
        return None
    if isinstance(raw, (bool, int, float)):
        return float(raw)
    text = str(raw).strip()
    if not text:
        return None
    text = re.sub(r"^(?:rs\.?|inr|usd)\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^[\u20b9$\u20ac\u00a3]\s*", "", text)
    match = re.match(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?", text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def _label(value) -> str:
    """Stable string form of a class label: 1, 1.0 and '1' all become '1'."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _norm_category(value) -> str:
    return _label(value).lower()


def _is_identifier_column(name: str, values: list) -> bool:
    tokens = _name_tokens(name)
    if str(name).lower() in _IDENTIFIER_NAMES or (tokens and tokens[-1] == "id"):
        return True
    present = [v for v in values if v not in (None, "")]
    n = len(present)
    if n >= 20 and _is_numeric(present):
        nums = sorted(float(v) for v in present)
        # 1..n (or 0..n-1) running index
        if len(set(nums)) == n and all(b - a == 1 for a, b in zip(nums, nums[1:])):
            return True
    if n >= 20 and not _is_numeric(present):
        distinct = len({str(v) for v in present})
        # a unique-ish text value per row (names, emails, ...) can only
        # be memorised, never generalised, and explodes the one-hot width
        if distinct > _MAX_CATEGORIES and distinct > 0.5 * n:
            return True
    return False


def _pick_positive(target_column: str, distinct: list[str]) -> tuple[str, str]:
    """Returns (negative_label, positive_label) for a two-class text target.

    The old code always took the alphabetically-last label as positive, which
    for e.g. {"Churned", "Retained"} silently made "Retained" the class being
    predicted. Prefer a label that reads as the affirmative/event class.
    """
    a, b = distinct
    target = target_column.lower()

    def positive_score(label: str) -> int:
        low = label.lower()
        if low in _POSITIVE_LABELS:
            return 2
        if low.startswith(("non", "not", "no_", "no ")):
            return 0
        if target and low.startswith(target[:5]):
            return 1
        if any(hint in low for hint in _EVENT_HINTS):
            return 1
        return 0

    sa, sb = positive_score(a), positive_score(b)
    if sa > sb:
        return b, a
    return a, b


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def _is_numeric(values: list) -> bool:
    saw = False
    for v in values:
        if v is None or v == "":
            continue
        saw = True
        try:
            # "nan"/"inf" parse as floats but would poison the mean/std and every
            # weight with NaN, silently producing NaN predictions.
            if not math.isfinite(float(v)):
                return False
        except (TypeError, ValueError):
            return False
    return saw


def _build_encoding(rows: list[dict], feature_columns: list[str]):
    numeric_columns, categorical_columns = [], []
    for col in feature_columns:
        values = [r.get(col) for r in rows]
        if _is_numeric(values):
            numeric_columns.append(col)
        else:
            categorical_columns.append(col)

    numeric_means, numeric_stds = {}, {}
    for col in numeric_columns:
        values = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
        mean = float(np.mean(values)) if values else 0.0
        std = float(np.std(values)) if values else 1.0
        numeric_means[col] = mean
        numeric_stds[col] = std or 1.0

    categorical_categories = {}
    for col in categorical_columns:
        cats = sorted({str(r[col]) for r in rows if r.get(col) not in (None, "")})
        categorical_categories[col] = cats

    feature_names: list[str] = list(numeric_columns)
    for col in categorical_columns:
        feature_names.extend(f"{col}={cat}" for cat in categorical_categories[col])

    return numeric_columns, numeric_means, numeric_stds, categorical_columns, categorical_categories, feature_names


def _encode_row(
    row: dict,
    numeric_columns,
    numeric_means,
    numeric_stds,
    categorical_columns,
    categorical_categories,
) -> tuple[np.ndarray, list[str], dict[str, str]]:
    """Returns (standardized feature vector, assumed_features, unseen_categories).

    `assumed_features` covers both a column the caller never supplied and one
    whose supplied value couldn't be read as a number; either way the column
    contributes exactly 0 (i.e. it is set to the training mean).
    """
    values: list[float] = []
    assumed: list[str] = []
    unseen: dict[str, str] = {}
    for col in numeric_columns:
        raw = row.get(col)
        number = None if raw in (None, "") else _to_float(raw)
        if number is None:
            values.append(0.0)  # standardized mean == 0 contribution
            assumed.append(col)
        else:
            values.append((number - numeric_means[col]) / numeric_stds[col])
    for col in categorical_columns:
        cats = categorical_categories[col]
        raw = row.get(col)
        vec = [0.0] * len(cats)
        if raw in (None, ""):
            assumed.append(col)
        else:
            wanted = _norm_category(raw)
            lowered = [c.strip().lower() for c in cats]
            if wanted in lowered:
                vec[lowered.index(wanted)] = 1.0
            else:
                unseen[col] = str(raw)  # left as all-zero: "none of the known categories"
        values.extend(vec)
    return np.array(values, dtype=float), assumed, unseen


def train(table: str, target_column: str, rows: list[dict]) -> TrainedModel:
    rows = [r for r in rows if r.get(target_column) not in (None, "")]
    if len(rows) < 2:
        raise ModelTrainingError(f"not enough non-null rows for target '{target_column}'")

    feature_columns: list[str] = []
    ignored_columns: list[str] = []
    for col in rows[0].keys():
        if col == target_column:
            continue
        if _is_identifier_column(col, [r.get(col) for r in rows]):
            ignored_columns.append(col)
        else:
            feature_columns.append(col)
    if not feature_columns:
        raise ModelTrainingError("no feature columns other than the target")

    target_values = [r[target_column] for r in rows]
    target_is_numeric = _is_numeric(target_values)
    distinct = sorted({_label(float(v)) if target_is_numeric else str(v).strip() for v in target_values})
    if len(distinct) < 2:
        raise ModelTrainingError(
            f"target '{target_column}' has the same value ({distinct[0]!r}) in every row -- "
            "there is nothing for a model to learn from"
        )

    (
        numeric_columns, numeric_means, numeric_stds,
        categorical_columns, categorical_categories, feature_names,
    ) = _build_encoding(rows, feature_columns)

    X = np.vstack([
        _encode_row(r, numeric_columns, numeric_means, numeric_stds, categorical_columns, categorical_categories)[0]
        for r in rows
    ])
    n, d = X.shape

    # A numeric target with exactly two distinct values (0/1 -- by far the
    # most common way a "churn" column is stored) is a CLASSIFICATION
    # problem. It used to fall into the ridge-regression branch, so
    # "will this customer churn or not" came back as a meaningless number
    # like 0.43 with an r2 score instead of a yes/no with a probability.
    if target_is_numeric and len(distinct) > 2:
        y = np.array([float(v) for v in target_values], dtype=float)
        y_mean = float(np.mean(y))
        X_aug = np.hstack([X, np.ones((n, 1))])
        reg = _RIDGE_LAMBDA * np.eye(d + 1)
        reg[-1, -1] = 0.0  # never regularize the bias term
        w_full = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
        weights, bias = w_full[:-1], float(w_full[-1])
        preds = X_aug @ w_full
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - y_mean) ** 2)) or 1e-9
        metric_name, metric_value = "r2", 1.0 - ss_res / ss_tot
        kind, pos, neg, baseline_accuracy = "regression", None, None, None
    elif len(distinct) == 2:
        if target_is_numeric:
            ordered = sorted({float(v) for v in target_values})
            neg_label, pos_label = _label(ordered[0]), _label(ordered[1])
            y = np.array([1.0 if float(v) == ordered[1] else 0.0 for v in target_values])
        else:
            neg_label, pos_label = _pick_positive(target_column, distinct)
            y = np.array([1.0 if str(v).strip() == pos_label else 0.0 for v in target_values])
        weights = np.zeros(d)
        bias = 0.0
        for _ in range(_LOGISTIC_ITERS):
            p = _sigmoid(X @ weights + bias)
            grad_w = X.T @ (p - y) / n + _LOGISTIC_L2 * weights
            grad_b = float(np.mean(p - y))
            weights -= _LOGISTIC_LR * grad_w
            bias -= _LOGISTIC_LR * grad_b
        preds = _sigmoid(X @ weights + bias) >= 0.5
        metric_name, metric_value = "accuracy", float(np.mean(preds == (y >= 0.5)))
        share_positive = float(np.mean(y))
        baseline_accuracy = max(share_positive, 1.0 - share_positive)
        kind, pos, neg = "classification", pos_label, neg_label
    else:
        raise ModelTrainingError(
            f"target '{target_column}' has {len(distinct)} distinct non-numeric values -- "
            "only numeric (regression) or two-class (classification) targets are supported"
        )

    return TrainedModel(
        table=table, target_column=target_column, kind=kind,
        feature_names=feature_names, weights=weights, bias=bias,
        numeric_columns=numeric_columns, numeric_means=numeric_means, numeric_stds=numeric_stds,
        categorical_columns=categorical_columns, categorical_categories=categorical_categories,
        positive_class=pos, negative_class=neg,
        train_row_count=n, metric_name=metric_name, metric_value=metric_value,
        baseline_accuracy=baseline_accuracy, ignored_columns=ignored_columns,
    )


def explain(model: TrainedModel, input_row: dict) -> PredictionExplanation:
    x, assumed, unseen = _encode_row(
        input_row, model.numeric_columns, model.numeric_means, model.numeric_stds,
        model.categorical_columns, model.categorical_categories,
    )
    per_feature = x * model.weights  # exact, elementwise -- this IS the contribution, not an estimate of it
    baseline = model.bias
    full_output = float(baseline + np.sum(per_feature))

    # Roll one-hot dummy contributions back up to their source column so
    # "region=west contributed +0.4" reads as one line, not one line per
    # category the input didn't select (which all contribute exactly 0).
    contributions: dict[str, float] = {}
    idx = 0
    for col in model.numeric_columns:
        contributions[col] = float(per_feature[idx])
        idx += 1
    for col in model.categorical_columns:
        n_cats = len(model.categorical_categories[col])
        contributions[col] = float(np.sum(per_feature[idx: idx + n_cats]))
        idx += n_cats

    if model.kind == "regression":
        return PredictionExplanation(
            prediction=full_output, probability=None,
            baseline=baseline, full_output=full_output,
            contributions=contributions, assumed_features=assumed, unseen_categories=unseen,
        )
    probability = float(_sigmoid(full_output))
    label = model.positive_class if probability >= 0.5 else model.negative_class
    return PredictionExplanation(
        prediction=label, probability=float(probability),
        baseline=baseline, full_output=full_output,
        contributions=contributions, assumed_features=assumed, unseen_categories=unseen,
    )


class ModelStore:
    """In-process cache of trained models, one per (table, target_column).

    Keyed by (table, target_column, row_count) rather than just
    (table, target_column) so the cache invalidates itself the moment the
    underlying data changes size -- the same trick graph/pipeline.py's
    kb_fingerprint uses for the semantic answer cache, and for the same
    reason: correctness by construction beats remembering to call
    invalidate() from every code path that can mutate the source data.
    A row *edit* that doesn't change the row count won't be caught by
    this (there's no update endpoint for structured uploads today, only
    upload/delete, so this is a non-issue in practice; noted here so it
    isn't a silent surprise if that changes).
    """

    # Bounded LRU: every (table, target, row_count) used to stay in memory for the
    # life of the process, including models for documents long since deleted.
    MAX_MODELS = 128

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: "OrderedDict[tuple[str, str, int], TrainedModel]" = OrderedDict()

    def get_or_train(self, table: str, target_column: str, rows: list[dict]) -> TrainedModel:
        cache_key = (table, target_column, len(rows))
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached
        model = train(table, target_column, rows)
        with self._lock:
            self._cache[cache_key] = model
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.MAX_MODELS:
                self._cache.popitem(last=False)
        return model

    def invalidate_table(self, table: str) -> None:
        """Forget every model trained on `table` (called when its document is deleted)."""
        with self._lock:
            for key in [k for k in self._cache if k[0] == table]:
                del self._cache[key]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


_store: ModelStore | None = None
_store_lock = threading.Lock()


def get_model_store() -> ModelStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = ModelStore()
    return _store
