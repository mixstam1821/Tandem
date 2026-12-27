"""Learned detection statistic.

Three searches give several correlated numbers; what separates a companion from noise is
their *pattern*: both data sets improving at one period, the same periastron angle, and a
velocity amplitude compatible with the photocentre orbit. A gradient-boosted classifier
learns that pattern from orbits injected into real stars versus the same stars shuffled.
Scores are only ever turned into claims through an empirical false-alarm probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .orbit import predicted_K

SEPARATE = ["S_ast", "S_rv", "ast_e", "rv_e", "lg_ast_P", "lg_rv_P", "n_ast", "n_rv"]
JOINT = ["S_joint", "S_min", "joint_score_ast", "joint_score_rv", "conflict", "d_omega", "lg_K_ratio",
         "joint_e", "lg_joint_P", "lg_a0_au", "same_ast", "same_rv"]


def features(d: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
    """`src` must be aligned with `d` row by row (it supplies the parallax)."""
    f = d.copy()
    plx = np.maximum(src.parallax.to_numpy(float), 1e-3)
    a0 = d.a0_mas.to_numpy() / plx
    kp = predicted_K(a0, np.sqrt(np.clip(1 - d.cosi.to_numpy() ** 2, 1e-4, 1)), d.joint_period.to_numpy(), d.joint_e.to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        f["lg_K_ratio"] = np.log10(d.K.to_numpy() / kp)  # 0 for a dark companion, > 0 if diluted
        f["lg_a0_au"] = np.log10(a0)
        for m in ("ast", "rv", "joint"):
            f[f"lg_{m}_P"] = np.log10(d[f"{m}_period"])
        for m in ("ast", "rv"):  # do the separate searches land on the joint period?
            f[f"same_{m}"] = np.log10(np.abs(np.log(d[f"{m}_period"] / d.joint_period)) + 1e-5)
    return f.replace([np.inf, -np.inf], np.nan)


def model(seed=0):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=.05, max_leaf_nodes=12, min_samples_leaf=40,
                                          l2_regularization=1., random_state=seed)


def score(clf, X) -> np.ndarray:
    return clf.decision_function(X)


def cross_scores(pos: pd.DataFrame, neg: pd.DataFrame, cols, folds=5):
    """Out-of-fold scores; every version of a host star stays in the same fold."""
    X = pd.concat([pos[cols], neg[cols]], ignore_index=True)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    g = np.r_[pos.source_id, neg.source_id]
    s = np.empty(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        s[te] = score(model().fit(X.iloc[tr], y[tr]), X.iloc[te])
    return s[: len(pos)], s[len(pos):]


def fap(null: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Empirical false-alarm probability with the conservative (k+1)/(n+1) estimator."""
    null = np.sort(null)
    return (len(null) - np.searchsorted(null, x, side="left") + 1) / (len(null) + 1)


def commit_period(d: pd.DataFrame) -> np.ndarray:
    """The single period reported per star: joint, unless the data sets see different orbits."""
    strong = np.where(d.S_ast >= d.S_rv, d.ast_period, d.rv_period)
    return np.where(d.conflict > 25, strong, d.joint_period)


def coincidence_scores(inj, good, swaps, survey, folds=5):
    """Score for 'both data sets follow the SAME orbit'.

    Negatives pair one star's astrometry with another star's velocities, so every
    instrumental effect and every genuine single-data-set orbit is present in the null.
    Returns out-of-fold scores for (inj, swaps, survey); a survey star is scored only by
    models that never saw it, in any role.
    """
    X = pd.concat([inj[JOINT], swaps[JOINT]], ignore_index=True)
    y = np.r_[np.ones(len(inj)), np.zeros(len(swaps))]
    fold = lambda s: (np.asarray(s, dtype=np.uint64) // np.uint64(32) * np.uint64(2654435761) >> np.uint64(16)) % folds  # noqa: E731
    host = np.r_[fold(inj.source_id), fold(swaps.source_id)]
    donor = np.r_[fold(inj.source_id), fold(swaps.rv_from)]
    use = np.r_[np.asarray(good, bool), np.ones(len(swaps), bool)]
    s, sv = np.empty(len(y)), np.empty(len(survey))
    fs = fold(survey.source_id)
    for k in range(folds):
        clf = model().fit(X[use & (host != k) & (donor != k)], y[use & (host != k) & (donor != k)])
        s[host == k] = score(clf, X[host == k])
        if (fs == k).any():
            sv[fs == k] = score(clf, survey.loc[fs == k, JOINT])
    return s[: len(inj)], s[len(inj):], sv
