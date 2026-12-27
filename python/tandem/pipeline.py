"""Region-level steps: ingest raw Parquet, calibrate uncertainties, build control samples."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import chi2

from .orbit import orbit_signal, predicted_K, YEAR
from .reduce import Epochs, RV_COLUMNS, pack, read_astrometry, reduce_velocities
from .search import _core

MIN_AST, MIN_RV = 20, 8
SOURCE_COLUMNS = ["source_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "bp_rp", "ruwe", "teff", "logg",
                  "ag", "radial_velocity", "radial_velocity_error", "rv_nb_transits", "ipd_frac_multi_peak",
                  "phot_variable_flag", "phot_variable_best_class", "grvs_mag", "vbroad"]


def ingest(raw: Path) -> tuple[Epochs, pd.DataFrame]:
    files = sorted(raw.glob("EpochAstrometryGoldenSample_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no epoch astrometry in {raw}; run scripts/download_region.sh")
    with ProcessPoolExecutor(min(4, len(files))) as ex:
        ast = pd.concat(ex.map(read_astrometry, files), ignore_index=True)
    vel = pd.concat([reduce_velocities(pq.read_table(f, columns=RV_COLUMNS))
                     for f in sorted(raw.glob("RvsEpochParametersSingle_*.parquet"))], ignore_index=True)
    src = pd.concat([pq.read_table(f, columns=SOURCE_COLUMNS).to_pandas()
                     for f in sorted(raw.glob("GaiaSourceWithRv_*.parquet"))], ignore_index=True)
    na, nv = ast.groupby("source_id").size(), vel.groupby("source_id").size()
    ids = np.intersect1d(np.intersect1d(na.index[na >= MIN_AST], nv.index[nv >= MIN_RV]), src.source_id)
    ep = pack(ast, vel, ids)
    return ep, src.set_index("source_id").loc[ids].reset_index()


def null_chi2(ep: Epochs) -> tuple[np.ndarray, np.ndarray]:
    """Chi2 of the no-orbit model for each star and data set."""
    one = _core.search_many(ep.aoff, ep.ta, ep.eta, ep.sa, ep.psi, ep.plx, ep.voff, ep.tv, ep.rv, ep.sv,
                            pmin=3000., pmax=4000., n_peaks=1, emax=0.)
    return one[:, 0], one[:, 1]


def _scale(z: np.ndarray, x: np.ndarray, y: np.ndarray, nbin=(14, 6)) -> np.ndarray:
    """41st-percentile error scale in equal-count cells of (x, then y), as for RUWE."""
    out = np.ones(len(z))
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    y = np.where(np.isfinite(y), y, np.nanmedian(y))
    for a in np.array_split(np.argsort(x), nbin[0]):
        for b in np.array_split(a[np.argsort(y[a])], nbin[1]):
            if len(b):
                out[b] = np.sqrt(np.percentile(z[b], 41))
    return out


def calibrate(ep: Epochs, src: pd.DataFrame) -> tuple[Epochs, pd.DataFrame]:
    """Rescale errors so that a typical single star has reduced chi2 = 1 in each data set."""
    ca, cv = null_chi2(ep)
    na, nv = ep.n_ast - 5, ep.n_rv - 1
    ka = _scale(ca / chi2.ppf(.41, na), src.phot_g_mean_mag.to_numpy(float), src.bp_rp.to_numpy(float))
    kv = _scale(cv / chi2.ppf(.41, nv), src.grvs_mag.to_numpy(float), src.bp_rp.to_numpy(float))
    new = Epochs(**{**ep.__dict__, "sa": ep.sa * np.repeat(ka, ep.n_ast), "sv": ep.sv * np.repeat(kv, ep.n_rv)})
    src = src.assign(k_ast=ka, k_rv=kv, redchi2_ast=ca / ka**2 / na, redchi2_rv=cv / kv**2 / nv)
    return new, src


def quiet(src: pd.DataFrame) -> np.ndarray:
    """Stars with no hint of an orbit in either data set: hosts for injections and noise nulls."""
    return np.flatnonzero((src.redchi2_ast < 1.3) & (src.redchi2_rv < 1.5) & (src.parallax > 5 * src.parallax_error))


def swap_partners(ep: Epochs, src: pd.DataFrame, rng, exclude_self=True) -> np.ndarray:
    """For each star a partner of similar brightness whose velocities it will borrow."""
    order = np.argsort(src.phot_g_mean_mag.to_numpy())
    n = len(order)
    step = rng.integers(1, max(2, min(400, n // 2)), n) * rng.choice([-1, 1], n)
    partner = np.empty(n, dtype=int)
    partner[order] = order[(np.arange(n) + step) % n]
    return partner


def shuffled(ep: Epochs, rng) -> Epochs:
    """Destroy any orbit by permuting whitened residuals between epochs of the same star."""
    eta, rv = np.empty_like(ep.eta), np.empty_like(ep.rv)
    for i in range(len(ep)):
        a, b = ep.aoff[i], ep.aoff[i + 1]
        t, y, s, psi, plx = ep.ast(i)
        L = np.c_[np.sin(psi), np.cos(psi), t * np.sin(psi) / YEAR, t * np.cos(psi) / YEAR, plx] / s[:, None]
        r = y / s - L @ np.linalg.lstsq(L, y / s, rcond=None)[0]
        eta[a:b] = rng.permutation(r) * np.sqrt(len(r) / max(len(r) - 5, 1)) * s
        c, d = ep.voff[i], ep.voff[i + 1]
        _, v, sv = ep.vel(i)
        w = 1 / sv**2
        z = (v - (w * v).sum() / w.sum()) / sv
        rv[c:d] = rng.permutation(z) * np.sqrt(len(z) / max(len(z) - 1, 1)) * sv
    return Epochs(**{**ep.__dict__, "eta": eta, "rv": rv})


def primary_mass(src: pd.DataFrame) -> np.ndarray:
    """Rough star mass: main-sequence mass-luminosity relation, 1.2 Msun for giants."""
    mg = src.phot_g_mean_mag + 5 * np.log10(np.maximum(src.parallax, 1e-3) / 100) - src.ag.fillna(0)
    m = 10 ** np.interp(mg, [-1, 1, 3, 4.7, 6, 8, 10, 12], np.log10([3.5, 2.2, 1.4, 1.0, .8, .6, .4, .2]))
    giant = (src.bp_rp > .95) & (mg < 3.6)
    return np.where(giant, 1.2, m)


def inject(ep: Epochs, src: pd.DataFrame, rng, pmin=20., pmax=2500., dark_fraction=.5) -> tuple[Epochs, pd.DataFrame]:
    """Add one realistic binary orbit to each star's real epochs."""
    n = len(ep)
    m1 = primary_mass(src)
    P = np.exp(rng.uniform(np.log(pmin), np.log(pmax), n))
    e = rng.uniform(0, np.where(P < 30, .3, .85))
    m2 = np.exp(rng.uniform(np.log(.02), np.log(5.), n))
    dark = rng.random(n) < dark_fraction
    dil = np.where(dark, 1., rng.uniform(.3, 1., n))
    cosi, w, W, phi = rng.uniform(-1, 1, n), *rng.uniform(0, 2 * np.pi, (3, n))
    a1 = (P / YEAR) ** (2 / 3) * m2 / (m1 + m2) ** (2 / 3)
    K = predicted_K(a1, np.sqrt(1 - cosi**2), P, e)
    a0 = a1 * dil * src.parallax.to_numpy()
    eta, rv = ep.eta.copy(), ep.rv.copy()
    for i in range(n):
        A, V = slice(ep.aoff[i], ep.aoff[i + 1]), slice(ep.voff[i], ep.voff[i + 1])
        d, v = orbit_signal(ep.ta[A], ep.psi[A], ep.tv[V], P[i], e[i], phi[i], a0[i], cosi[i], w[i], W[i], K[i])
        eta[A] += d
        rv[V] += v
    truth = pd.DataFrame(dict(source_id=ep.source_id, P=P, e=e, m1=m1, m2=m2, dilution=dil, dark=dark, a0=a0, K=K, cosi=cosi))
    return Epochs(**{**ep.__dict__, "eta": eta, "rv": rv}), truth
