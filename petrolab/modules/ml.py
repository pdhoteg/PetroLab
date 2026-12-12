"""Machine learning on well logs: classify a discrete log, or predict a curve.

Two tasks over one or more training wells:

- **Classification** of a discrete log (lithology, facies, flow unit, rock
  type, a sand flag, or classes cut from a continuous log) with a random
  forest, which also gives the probability of each class.
- **Regression** of a continuous curve or of core data (permeability, FZI,
  porosity, sonic, shear sonic, TOC, ...) with gradient boosting, a random
  forest, or an ensemble of neural networks (multilayer perceptrons).
  Skewed positive targets such as permeability train as log10 so that they
  can never come out negative.

Validation holds out data the way a new well would be: at random, whole
wells, the bottom of every well, or each well in turn (leave one well out).
Scaling and the log transform sit inside the model, so they are fitted on
each fold's training data only.

Logs are matched across wells by name, then by the kinds in
``petrolab.well.ALIASES`` (e.g. RHOZ for RHOB, TNPH for NPHI).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor, VotingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold, StratifiedKFold,
                                     train_test_split)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from ..well import ALIASES, Well

REGRESSORS = ("gradient boosting", "random forest", "neural network")
VALIDATIONS = ("random", "blind wells", "depth block", "leave one well out")


# ----- logs across wells -------------------------------------------------------
def kind_of(name: str) -> str | None:
    """The alias kind of a mnemonic (e.g. 'nphi' for TNPH), if any"""
    name = name.upper()
    for kind, names in ALIASES.items():
        if name in names:
            return kind
    return None


def match(well: Well, name: str) -> str | None:
    """The curve of well that stands for name: the same mnemonic or the same kind"""
    if name.upper() in well:
        return name.upper()
    kind = kind_of(name)
    return well.find(kind) if kind else None


def common_curves(wells: list[Well]) -> list[str]:
    """Curves of the first well that every well has (by name or kind)"""
    if not wells:
        return []
    return [n for n in wells[0].names if all(match(w, n) for w in wells[1:])]


def samples(wells: list[Well], features: list[str], target: str | None,
            core_column: str | None = None, intervals: dict | None = None) -> pd.DataFrame:
    """One row per usable depth: WELL, DEPTH, the features and TARGET.

    The target is a curve (target) or a column of each well's core table
    (core_column), with the logs taken at the plug depths by linear
    interpolation. Rows with a missing value are dropped. intervals maps a
    well name to (top, base)."""
    frames = []
    for w in wells:
        cols = {f: match(w, f) for f in features}
        if any(v is None for v in cols.values()):
            continue
        top, base = (intervals or {}).get(w.name, (None, None))
        if core_column:
            if w.core is None or core_column not in w.core:
                continue
            c = w.core
            depth = c["DEPTH"].to_numpy(float)
            data = {f: np.interp(depth, w.depth, w[cols[f]], left=np.nan, right=np.nan)
                    for f in features}
            y = c[core_column].to_numpy(float)
        else:
            t = match(w, target) if target else None
            if t is None:
                continue
            depth = w.depth
            data = {f: w[cols[f]] for f in features}
            y = w[t]
        df = pd.DataFrame({"WELL": w.name, "DEPTH": depth, **data, "TARGET": y})
        if top is not None:
            df = df[df["DEPTH"] >= top]
        if base is not None:
            df = df[df["DEPTH"] <= base]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["WELL", "DEPTH", *features, "TARGET"])
    df = pd.concat(frames, ignore_index=True)
    return df[np.isfinite(df[features + ["TARGET"]].to_numpy(float)).all(axis=1)] \
        .reset_index(drop=True)


def to_classes(values, cutoffs) -> np.ndarray:
    """Classes 1, 2, ... from cut-offs in increasing order (class 1: <= the first)"""
    v = np.asarray(values, float)
    out = np.digitize(v, np.sort(np.asarray(cutoffs, float)), right=True) + 1.0
    return np.where(np.isfinite(v), out, np.nan)


def correlation(df: pd.DataFrame, cols: list[str], method: str = "spearman") -> pd.DataFrame:
    return df[cols].corr(method=method)


def redundant(df: pd.DataFrame, features: list[str], threshold: float = 0.85,
              method: str = "spearman", target: str = "TARGET") -> list[str]:
    """Logs to drop: of each pair correlated above threshold, the one less
    correlated with the target"""
    c = df[features + [target]].corr(method=method).abs()
    keep = list(features)
    drop = []
    pairs = sorted(((c.loc[a, b], a, b) for i, a in enumerate(features)
                    for b in features[i + 1:]), reverse=True)
    for r, a, b in pairs:
        if r <= threshold or a in drop or b in drop:
            continue
        worse = a if c.loc[a, target] < c.loc[b, target] else b
        drop.append(worse)
        keep.remove(worse)
    return drop


# ----- validation splits -----------------------------------------------------------
def split(df: pd.DataFrame, method: str, test_size: float = 0.25, blind=(), seed: int = 0,
          stratify: bool = False) -> list[tuple[np.ndarray, np.ndarray]]:
    """Train and test row indices: one pair, or one per well for leave one well out"""
    idx = np.arange(len(df))
    wells = df["WELL"].to_numpy()
    if method == "leave one well out":
        return [(idx[wells != w], idx[wells == w]) for w in pd.unique(wells)]
    if method == "blind wells":
        test = np.isin(wells, list(blind))
        return [(idx[~test], idx[test])]
    if method == "depth block":
        test = np.zeros(len(df), bool)
        for w in pd.unique(wells):
            k = idx[wells == w]
            cut = np.quantile(df["DEPTH"].to_numpy()[k], 1 - test_size)
            test[k[df["DEPTH"].to_numpy()[k] > cut]] = True
        return [(idx[~test], idx[test])]
    y = df["TARGET"].to_numpy()
    strat = y if stratify and np.unique(y, return_counts=True)[1].min() >= 2 else None
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
    return [(np.sort(tr), np.sort(te))]


def folds(df: pd.DataFrame, n: int = 5, seed: int = 0, classify: bool = False):
    """Cross-validation for tuning: by well with 3 or more wells, else k-fold"""
    nw = df["WELL"].nunique()
    if nw >= 3:
        return GroupKFold(n_splits=min(n, nw)), df["WELL"].to_numpy()
    if classify:
        return StratifiedKFold(n_splits=n, shuffle=True, random_state=seed), None
    return KFold(n_splits=n, shuffle=True, random_state=seed), None


# ----- models ----------------------------------------------------------------------
@dataclass
class Model:
    """A fitted model with what it needs to be applied to another well"""
    task: str                       # "classify" or "regress"
    features: list[str]
    target: str
    estimator: object
    classes: list = field(default_factory=list)
    log_target: bool = False
    algorithm: str = "random forest"
    params: dict = field(default_factory=dict)

    def predict_frame(self, X: pd.DataFrame):
        """Prediction for rows of features (and class probabilities)"""
        Xv = X[self.features].to_numpy(float)
        if self.task == "classify":
            p = self.estimator.predict_proba(Xv)
            return np.asarray(self.estimator.classes_)[p.argmax(axis=1)], p
        return self.estimator.predict(Xv), None

    def apply(self, well: Well, top: float | None = None, base: float | None = None):
        """Predict along a well; NaN where an input is missing or outside top–base.

        Returns (prediction, confidence): confidence is the probability of the
        predicted class for a classifier and None for a regressor."""
        cols = {f: match(well, f) for f in self.features}
        missing = [f for f, c in cols.items() if c is None]
        if missing:
            raise KeyError(f"{well.name} has no curve for {', '.join(missing)}")
        X = pd.DataFrame({f: well[c] for f, c in cols.items()})
        ok = np.isfinite(X.to_numpy(float)).all(axis=1) & well.interval(top, base)
        pred = np.full(len(X), np.nan)
        conf = np.full(len(X), np.nan) if self.task == "classify" else None
        if ok.any():
            y, p = self.predict_frame(X[ok])
            pred[ok] = y
            if p is not None:
                conf[ok] = p.max(axis=1)
        return pred, conf


def classifier(n_estimators: int = 200, max_depth: int | None = None, min_samples_leaf: int = 1,
               max_features="sqrt", max_leaf_nodes: int | None = None,
               class_weight: str | None = None, seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth or None,
                                  min_samples_leaf=min_samples_leaf, max_features=max_features,
                                  max_leaf_nodes=max_leaf_nodes or None,
                                  class_weight=class_weight, random_state=seed, n_jobs=-1)


def regressor(algorithm: str = "gradient boosting", log_target: bool = False, seed: int = 0,
              **p):
    """A regressor; the inputs are robust-scaled for the neural network and the
    target taken as log10 when log_target, all inside the model"""
    if algorithm == "gradient boosting":
        est = GradientBoostingRegressor(
            n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
            max_depth=p.get("max_depth", 3), min_samples_leaf=p.get("min_samples_leaf", 5),
            subsample=p.get("subsample", 0.8), random_state=seed)
    elif algorithm == "random forest":
        est = RandomForestRegressor(
            n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth") or None,
            min_samples_leaf=p.get("min_samples_leaf", 2), max_features=p.get("max_features", 1.0),
            random_state=seed, n_jobs=-1)
    elif algorithm == "neural network":
        def net(s):
            return MLPRegressor(hidden_layer_sizes=tuple(p.get("hidden", (32, 16))),
                                activation=p.get("activation", "tanh"),
                                alpha=p.get("alpha", 1e-3),
                                learning_rate_init=p.get("learning_rate", 1e-3),
                                max_iter=p.get("max_iter", 800),
                                early_stopping=p.get("early_stopping", True),
                                validation_fraction=0.15,
                                n_iter_no_change=p.get("patience", 30), random_state=s)
        n = int(p.get("ensemble", 5))
        nets = [make_pipeline(RobustScaler(), net(seed + k)) for k in range(n)]
        est = nets[0] if n == 1 else VotingRegressor([(f"net{k}", m) for k, m in enumerate(nets)])
    else:
        raise ValueError(f"unknown algorithm {algorithm}")
    if log_target:
        return TransformedTargetRegressor(regressor=est, func=np.log10,
                                          inverse_func=lambda v: 10.0 ** v)
    return est


def wants_log(y) -> bool:
    """Log10 for positive targets spanning more than a decade with a long right tail"""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if len(y) < 3 or y.min() <= 0:
        return False
    return (np.percentile(y, 95) / np.percentile(y, 5) > 10) and (np.mean(y) > np.median(y))


def fit(df: pd.DataFrame, features: list[str], task: str, target: str = "TARGET",
        algorithm: str = "random forest", log_target: bool = False, seed: int = 0,
        **params) -> Model:
    X, y = df[features].to_numpy(float), df["TARGET"].to_numpy()
    if task == "classify":
        est = classifier(seed=seed, **params)
        est.fit(X, y)
        return Model("classify", list(features), target, est, list(est.classes_),
                     algorithm="random forest", params=params)
    y = y.astype(float)
    if log_target:
        keep = y > 0
        X, y = X[keep], y[keep]
    est = regressor(algorithm, log_target, seed, **params)
    est.fit(X, y)
    return Model("regress", list(features), target, est, log_target=log_target,
                 algorithm=algorithm, params=params)


# ----- validation ----------------------------------------------------------------
def scores(y_true, y_pred, task: str, log_target: bool = False) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred).astype(y_true.dtype)
    if task == "classify":
        return {"accuracy": accuracy_score(y_true, y_pred),
                "macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    yt, yp = y_true.astype(float), y_pred.astype(float)
    out = {"R²": r2_score(yt, yp), "RMSE": float(np.sqrt(mean_squared_error(yt, yp)))}
    if log_target:
        ok = (yt > 0) & (yp > 0)
        lt, lp = np.log10(yt[ok]), np.log10(yp[ok])
        out.update({"R² (log10)": r2_score(lt, lp),
                    "RMSE (log10)": float(np.sqrt(mean_squared_error(lt, lp))),
                    "within ×3": float(np.mean(np.abs(lt - lp) <= np.log10(3)))})
    return out


def report(y_true, y_pred, classes) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    return pd.DataFrame({"class": classes, "precision": p, "recall": r, "F1": f, "support": n})


def validate(df: pd.DataFrame, features: list[str], task: str, method: str = "random",
             test_size: float = 0.25, blind=(), seed: int = 0, algorithm: str = "random forest",
             log_target: bool = False, permutation: bool = True, **params) -> dict:
    """Train on the training part, predict the held-out part.

    With leave one well out every well is predicted by a model trained on the
    others. Returns PRED (and CONF for classes) for every held-out row, SET
    ('train' or 'test'), the scores, the confusion matrix and the feature
    importances of the (last) model."""
    out = df[["WELL", "DEPTH", "TARGET"]].copy()
    out["PRED"] = np.nan if task == "regress" else None
    out["CONF"] = np.nan
    out["SET"] = "train"
    model = None
    per_well = {}
    for tr, te in split(df, method, test_size, blind, seed, stratify=task == "classify"):
        if len(tr) == 0 or len(te) == 0:
            raise ValueError("The split leaves no training or no test data.")
        model = fit(df.iloc[tr], features, task, algorithm=algorithm, log_target=log_target,
                    seed=seed, **params)
        pred, prob = model.predict_frame(df.iloc[te])
        out.iloc[te, out.columns.get_loc("PRED")] = pred
        if prob is not None:
            out.iloc[te, out.columns.get_loc("CONF")] = prob.max(axis=1)
        out.iloc[te, out.columns.get_loc("SET")] = "test"
        if method == "leave one well out":
            w = df["WELL"].iloc[te[0]]
            per_well[w] = scores(df["TARGET"].iloc[te], pred, task, log_target)
    test = out["SET"] == "test"
    res = {"predictions": out, "model": model, "per_well": per_well,
           "scores": scores(out.loc[test, "TARGET"], out.loc[test, "PRED"], task, log_target)}
    imp = {"impurity": getattr(_inner(model.estimator), "feature_importances_", None)}
    if permutation and method != "leave one well out":
        te = np.where(test)[0]
        r = permutation_importance(model.estimator, df.iloc[te][features].to_numpy(float),
                                   df["TARGET"].iloc[te].to_numpy(), n_repeats=5,
                                   random_state=seed, n_jobs=-1)
        imp["permutation"] = r.importances_mean
    res["importance"] = pd.DataFrame({k: v for k, v in imp.items() if v is not None},
                                     index=features)
    if task == "classify":
        classes = sorted(pd.unique(df["TARGET"]))
        yt = out.loc[test, "TARGET"].to_numpy()
        yp = out.loc[test, "PRED"].to_numpy().astype(yt.dtype)
        res["classes"] = classes
        res["confusion"] = confusion_matrix(yt, yp, labels=classes)
        res["report"] = report(yt, yp, classes)
    return res


def _inner(est):
    """The estimator inside a target transform"""
    return getattr(est, "regressor_", est)


def tune(df: pd.DataFrame, features: list[str], task: str, grid: dict, seed: int = 0,
         algorithm: str = "random forest", log_target: bool = False) -> pd.DataFrame:
    """Grid search by cross-validation (by well with 3 or more wells).

    Scores are macro F1 for classes and R² (on log10 when log_target) for
    curves. Returns one row per combination, best first."""
    X, y = df[features].to_numpy(float), df["TARGET"].to_numpy()
    cv, groups = folds(df, seed=seed, classify=task == "classify")
    if task == "classify":
        est, scoring = classifier(seed=seed), "f1_macro"
    else:
        if algorithm == "neural network":
            raise ValueError("Tune the neural network by hand: a grid of ensembles is slow.")
        y = y.astype(float)
        if log_target:                      # tune on log10 directly
            keep = y > 0
            X, y, groups = X[keep], np.log10(y[keep]), None if groups is None else groups[keep]
        est, scoring = regressor(algorithm, False, seed), "r2"
    gs = GridSearchCV(est, grid, scoring=scoring, cv=cv, n_jobs=-1)
    gs.fit(X, y, groups=groups)
    res = pd.DataFrame(gs.cv_results_["params"])
    res["score"] = gs.cv_results_["mean_test_score"]
    res["± sd"] = gs.cv_results_["std_test_score"]
    return res.sort_values("score", ascending=False).reset_index(drop=True)


def mode_filter(classes, n: int = 5) -> np.ndarray:
    """Most common class in a running window of n samples (NaN kept)"""
    c = np.asarray(classes, float)
    if n <= 1:
        return c.copy()
    out = c.copy()
    h = n // 2
    for i in range(len(c)):
        if not np.isfinite(c[i]):
            continue
        w = c[max(0, i - h): i + h + 1]
        w = w[np.isfinite(w)]
        vals, counts = np.unique(w, return_counts=True)
        best = vals[counts == counts.max()]
        out[i] = c[i] if c[i] in best else best[0]
    return out
