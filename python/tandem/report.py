"""Build results/report.html, a self-contained page, from the pipeline's output files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import _core
from .orbit import YEAR, basis, orbit_signal, thiele_innes
from .reduce import Epochs


def system(ep: Epochs, r) -> dict:
    """Everything the page draws for one star."""
    i = int(np.searchsorted(ep.source_id, r.source_id))
    ta, eta, sa, psi, plx = ep.ast(i)
    tv, rv, sv = ep.vel(i)
    cosi = np.cos(np.radians(r.incl_deg))
    d, v = orbit_signal(ta, psi, tv, r.period, r.e, r.phi, r.a0_mas, cosi, r.omega, r.Omega, r.K)
    L = np.c_[np.sin(psi), np.cos(psi), ta * np.sin(psi) / YEAR, ta * np.cos(psi) / YEAR, plx] / sa[:, None]
    y = (eta - d) / sa
    res = (y - L @ np.linalg.lstsq(L, y, rcond=None)[0]) * sa
    A, B, F, G = thiele_innes(r.a0_mas, cosi, r.omega, r.Omega)
    X, Y, _, _ = basis(ta, r.period, r.e, r.phi)
    east, north = B * X + G * Y, A * X + F * Y
    tt = np.linspace(0, r.period, 121)
    Xc, Yc, _, _ = basis(tt, r.period, r.e, r.phi)
    _, vc = orbit_signal(tt[:0], tt[:0], tt, r.period, r.e, r.phi, 0, 0, r.omega, 0, r.K)
    w = 1 / sv**2
    gamma = (w * (rv - v)).sum() / w.sum()
    pg = np.asarray(_core.periodogram(ta, eta, sa, psi, plx, tv, rv, sv, pmin=10., pmax=3000., oversample=5.))
    # keep the peak of each of 260 log-period bins, so no narrow peak is lost
    b = np.digitize(np.log(pg[:, 0]), np.linspace(np.log(10), np.log(3000), 261))
    g = pd.DataFrame(pg, columns=["p", "a", "v"]).groupby(b).agg(p=("p", "median"), a=("a", "max"), v=("v", "max"))
    rnd = lambda x, n=3: np.round(np.asarray(x, float), n).tolist()  # noqa: E731
    num = lambda k: None if not np.isfinite(r[k]) else float(f"{r[k]:.5g}")  # noqa: E731
    return {"id": str(r.source_id), "grade": r.grade, "region": r.region,
            **{k: num(k) for k in ("period", "period_err", "e", "K", "K_err", "a0_mas", "a0_mas_err", "incl_deg", "parallax", "darkness",
                                   "darkness_err", "m1", "m2", "S_ast", "S_rv", "phot_g_mean_mag", "rchi2", "a0_au", "fap")},
            "path": [rnd(B * Xc + G * Yc), rnd(A * Xc + F * Yc)],
            "sky": [rnd(east + res * np.sin(psi)), rnd(north + res * np.cos(psi))],
            "vc": rnd(vc, 2), "rv": [rnd((tv / r.period) % 1), rnd(rv - gamma, 2), rnd(sv, 2)],
            "pg": [rnd(g.p, 2), rnd(np.maximum(g.a, 0), 1), rnd(np.maximum(g.v, 0), 1)]}


def build(root: Path, regions: list[str]) -> Path:
    S, frames, sys = [], [], []
    for n in regions:
        S.append(json.loads((root / f"results/{n}_summary.json").read_text()))
        f = pd.read_csv(root / f"results/{n}_orbits.csv").assign(region=n)
        frames.append(f)
        ep = Epochs.load(root / f"data/cache/{n}_cal.npz")
        sys += [system(ep, r) for _, r in f[f.new & (f.grade == "A")].iterrows()]
    f = pd.concat(frames)
    k = f[f.esa_period.notna()]
    data = {"summary": S, "systems": sorted(sys, key=lambda s: -min(s["S_ast"], s["S_rv"])),
            "known": [[float(f"{a:.4g}"), float(f"{b:.4g}")] for a, b in zip(k.esa_period, k.period)],
            "counts": {"new": int(f.new.sum()), "A": int((f.new & (f.grade == "A")).sum()), "orbits": len(f)}}
    oo = pd.read_csv(root / "results/openorbit_check.csv").set_index("source_id")
    for s in sys:  # raises if the check is stale
        r = oo.loc[int(s["id"])]
        s["oo"] = "accepts" if r.openorbit_accepts else "same period, rejected" if r.same_period else "not found"
    page = (Path(__file__).parent / "report_template.html").read_text()
    out = root / "results/report.html"
    out.write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"), allow_nan=False)))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("regions", nargs="+")
    a.add_argument("--root", type=Path, default=Path.cwd())
    o = a.parse_args()
    p = build(o.root, o.regions)
    print(p, f"{p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
