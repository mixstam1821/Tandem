"""Array-in, DataFrame-out wrapper around the Rust search."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import _core
from .orbit import a1_sini_au, campbell, rv_elements
from .reduce import Epochs

MODES = ("ast", "rv", "joint")
_PAR = ["period", "e", "phi", "gain_ast", "gain_rv", "score_ast", "score_rv", "A", "B", "F", "G", "C", "H"]


def search(ep: Epochs, **kw) -> pd.DataFrame:
    out = _core.search_many(ep.aoff, ep.ta, ep.eta, ep.sa, ep.psi, ep.plx, ep.voff, ep.tv, ep.rv, ep.sv, **kw)
    d = pd.DataFrame(out, columns=["chi2_ast0", "chi2_rv0"] + [f"{m}_{p}" for m in MODES for p in _PAR])
    d.insert(0, "source_id", ep.source_id)
    d["n_ast"], d["n_rv"] = ep.n_ast, ep.n_rv
    return add_statistics(d)


def add_statistics(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["S_ast"], d["S_rv"] = d.ast_score_ast, d.rv_score_rv
    d["S_joint"] = d.joint_score_ast + d.joint_score_rv
    # Price of forcing one orbit on both; large when they see different orbits (triples).
    d["conflict"] = d.S_ast + d.S_rv - d.S_joint
    # Evidence the second data set adds at the shared orbit: the coincidence statistic.
    d["S_min"] = np.minimum(d.joint_score_ast, d.joint_score_rv)
    a0, cosi, w, _ = campbell(*(d[f"joint_{k}"].to_numpy() for k in "ABFG"))
    K, wr = rv_elements(d.joint_C.to_numpy(), d.joint_H.to_numpy(), d.joint_e.to_numpy())
    d["a0_mas"], d["cosi"], d["K"] = a0, cosi, K
    d["a1sini_au"] = a1_sini_au(K, d.joint_period, d.joint_e)
    dw = np.abs(np.angle(np.exp(2j * (w - wr)))) / 2
    d["d_omega"] = dw  # 0..pi/2; both data sets must agree on omega modulo pi
    return d
