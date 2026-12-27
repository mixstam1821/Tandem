"""Physical fits, quality grades, and comparison with the published DR4 orbits."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from .orbit import companion_mass, constrained_fit
from .pipeline import primary_mass
from .reduce import Epochs

ORBIT_TABLES = ["NssTwoBodyOrbit", "NssTwoBodyOrbitSupp", "RvsTwoBodyOrbit"]
TREND_TABLES = ["NssAccelerationAstro", "NssAccelerationAstroSupp", "NssNonLinearSpectro"]


def published(raw: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """All ESA orbits in the region (source_id, period, type), and ids with only a trend."""
    def load(name):
        fs = sorted(raw.glob(f"{name}_[0-9]*.parquet"))
        if not fs:
            raise FileNotFoundError(f"{name} missing in {raw}: novelty cannot be judged; rerun download_region.sh")
        return pd.concat([pq.read_table(f).to_pandas() for f in fs], ignore_index=True)
    orb = []
    for n in ORBIT_TABLES:
        t = load(n)
        t["solution_type"] = t.solution_type.astype(str) if "solution_type" in t else n
        orb.append(t[["source_id", "period", "solution_type"]])
    return pd.concat(orb, ignore_index=True), np.unique(np.concatenate([load(n).source_id.to_numpy() for n in TREND_TABLES]))


def _fit(job):
    ast, vel, P, e, phi, lin = job
    return constrained_fit(ast, vel, P, e, phi, lin)


def fit_candidates(ep: Epochs, src: pd.DataFrame, sv: pd.DataFrame, max_fap: float, workers=8) -> pd.DataFrame:
    ix = np.flatnonzero(sv.fap < max_fap)
    jobs = [(ep.ast(i), ep.vel(i), r.joint_period, r.joint_e, r.joint_phi, [r[f"joint_{c}"] for c in "ABFGCH"])
            for i, r in zip(ix, (sv.iloc[i] for i in ix))]
    with ProcessPoolExecutor(workers) as ex:
        f = pd.DataFrame(list(ex.map(_fit, jobs, chunksize=8)))
    f.insert(0, "source_id", sv.source_id.to_numpy()[ix])
    f = f.merge(sv[["source_id", "S_ast", "S_rv", "S_joint", "S_min", "conflict", "d_omega", "coinc", "fap", "n_ast", "n_rv"]], on="source_id")
    f = f.merge(src.drop(columns=["parallax", "parallax_error"]), on="source_id")
    f["m1"] = primary_mass(f)
    # Companion mass from the velocity orbit; valid whether or not the companion is luminous.
    f["m2"] = [companion_mass(a, b) for a, b in zip(f.fm_spec, f.m1)]
    f["rchi2"] = f.chi2 / f.dof
    f["grade"] = np.where(grade_a(f), "A", "B")
    return f


def grade_a(f: pd.DataFrame, baseline=2000.) -> pd.Series:
    """Well-measured, physically possible single-orbit solutions."""
    return ((f.rchi2 < 2) & (f.a0_mas > 4 * f.a0_mas_err) & (f.K > 4 * f.K_err) & (f.period < .8 * baseline)
            & (f.period > 5 * f.period_err) & (f.e < .9) & (f.conflict < 12) & (f.darkness_err < .5)
            & (f.darkness < 1 + 2 * f.darkness_err) & (f.parallax > 5 * f.parallax_err))


def mark_published(f: pd.DataFrame, raw: Path) -> pd.DataFrame:
    orb, trend = published(raw)
    f = f.copy()
    f["new"] = ~f.source_id.isin(orb.source_id)
    f["esa_trend"] = f.source_id.isin(trend)
    best = {}
    ours = f.set_index("source_id").period
    for s, p, t in orb[orb.source_id.isin(f.source_id)].itertuples(index=False):
        if s not in best or abs(np.log(p / ours[s])) < abs(np.log(best[s][0] / ours[s])):
            best[s] = (p, t)
    f["esa_period"] = f.source_id.map({s: v[0] for s, v in best.items()})
    f["esa_type"] = f.source_id.map({s: v[1] for s, v in best.items()})
    return f


def mark_dr3(f: pd.DataFrame, table: Path, radius_arcsec=1.5) -> pd.DataFrame:
    """Attach the older Gaia DR3 orbit, matched on position because DR4 may renumber sources."""
    if not table.exists():
        raise FileNotFoundError(f"{table} missing: run scripts/fetch_dr3_orbits.py")
    d = pd.read_parquet(table).dropna(subset=["ra", "dec"])
    unit = lambda r, e: np.c_[np.cos(e) * np.cos(r), np.cos(e) * np.sin(r), np.sin(e)]  # noqa: E731
    tree = cKDTree(unit(np.radians(d.ra.to_numpy()), np.radians(d.dec.to_numpy())))
    dist, j = tree.query(unit(np.radians(f.ra.to_numpy()), np.radians(f.dec.to_numpy())))
    hit = dist < np.radians(radius_arcsec / 3600)
    f = f.copy()
    f["dr3_period"] = np.where(hit, d.period.to_numpy()[j], np.nan)
    f["new"] &= ~hit
    return f


def triples(sv: pd.DataFrame) -> pd.DataFrame:
    """Two strong but incompatible orbits: hierarchical-triple candidates (or blends)."""
    t = sv[(sv.conflict > 50) & (sv.S_ast > 80) & (sv.S_rv > 60) & (np.abs(np.log(sv.ast_period / sv.rv_period)) > .5)]
    return t[["source_id", "ast_period", "rv_period", "S_ast", "S_rv", "conflict"]].sort_values("conflict", ascending=False)
