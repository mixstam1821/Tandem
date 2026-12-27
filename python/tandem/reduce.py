"""Turn raw Gaia DR4 epoch tables into clean per-transit measurements.

The astrometric recipe follows El-Badry et al. 2026 (OpenOrbit, Sec. 2.2): AF CCDs
used by AGIS only, no blended/multipeak transits, ccd_proc_flags & 0x50 rejected,
5-sigma clip about the transit median, at least 3 CCDs, inverse-variance average.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REF_DAYS = 2457936.875 - 2455197.5  # J2017.5 in days since J2010.0 (TCB)
NS_PER_DAY = 86400e9
BAD_CCD = 0x0050

AST_COLUMNS = ["source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle", "parallax_factor_al",
               "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al", "ccd_proc_flags", "multipeak", "blended"]
RV_COLUMNS = ["source_id", "rv_validity_flag", "radial_velocity", "radial_velocity_error", "obs_time_rv",
              "obs_time_bary_corr", "rv_assumed_sb2"]


@dataclass
class Epochs:
    """Many stars in compressed-row layout; star i owns rows aoff[i]:aoff[i+1]."""
    source_id: np.ndarray
    aoff: np.ndarray
    ta: np.ndarray   # days since J2017.5, barycentric
    eta: np.ndarray  # along-scan position, mas
    sa: np.ndarray
    psi: np.ndarray  # scan angle, rad
    plx: np.ndarray  # along-scan parallax factor
    voff: np.ndarray
    tv: np.ndarray
    rv: np.ndarray   # km/s
    sv: np.ndarray

    def __len__(self):
        return len(self.source_id)

    @property
    def n_ast(self):
        return np.diff(self.aoff)

    @property
    def n_rv(self):
        return np.diff(self.voff)

    def ast(self, i):
        s = slice(self.aoff[i], self.aoff[i + 1])
        return self.ta[s], self.eta[s], self.sa[s], self.psi[s], self.plx[s]

    def vel(self, i):
        s = slice(self.voff[i], self.voff[i + 1])
        return self.tv[s], self.rv[s], self.sv[s]

    def take(self, idx, rv_idx=None) -> "Epochs":
        """Select stars. `rv_idx` takes the velocities from *different* stars (swap null)."""
        idx = np.asarray(idx)
        rv_idx = idx if rv_idx is None else np.asarray(rv_idx)
        a, ao = _gather(self.aoff, idx)
        v, vo = _gather(self.voff, rv_idx)
        return Epochs(self.source_id[idx], ao, *(getattr(self, c)[a] for c in ("ta", "eta", "sa", "psi", "plx")),
                      vo, *(getattr(self, c)[v] for c in ("tv", "rv", "sv")))

    def save(self, path):
        np.savez(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(**{f.name: z[f.name] for f in fields(cls)})


def _gather(off, idx):
    n = (off[1:] - off[:-1])[idx]
    new = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    rows = np.repeat(off[:-1][idx] - new[:-1], n) + np.arange(new[-1])
    return rows, new


def _matrix(col, dtype, fill, width=10) -> np.ndarray:
    """(n, 10) array from a list-typed column, padding short or null lists."""
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if isinstance(arr, pa.ChunkedArray):
        arr = pa.concat_arrays(arr.chunks)
    n = len(arr)
    out = np.full((n, width), fill, dtype=dtype)
    lens = arr.value_lengths().fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    if lens.max(initial=0) > width:
        raise ValueError(f"expected at most {width} CCDs, found {lens.max()}")
    vals = arr.flatten()
    vals = vals.fill_null(fill) if vals.null_count else vals
    rows = np.repeat(np.arange(n), lens)
    cols = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    out[rows, cols] = vals.to_numpy(zero_copy_only=False).astype(dtype)
    return out


def reduce_astrometry(t: pa.Table) -> pd.DataFrame:
    """CCD-level table -> one row per accepted transit."""
    x = _matrix(t["centroid_pos_al"], float, np.nan)
    s = _matrix(t["centroid_pos_error_al"], float, np.nan)
    good = _matrix(t["used_by_agis_al"], bool, False)
    good &= (_matrix(t["ccd_proc_flags"], np.int64, 0) & BAD_CCD) == 0
    good &= np.isfinite(x) & np.isfinite(s) & (s > 0)
    good[:, 0] = False  # sky mapper
    flag = lambda c: t[c].fill_null(False).to_numpy().astype(bool)  # noqa: E731
    good &= ~(flag("multipeak") | flag("blended"))[:, None]
    keep = good.sum(1) >= 3
    x, s, good = x[keep], s[keep], good[keep]
    med = np.nanmedian(np.where(good, x, np.nan), axis=1)
    good &= np.abs(x - med[:, None]) <= 5 * np.where(good, s, 1.0)
    w = np.where(good, 1 / np.where(good, s, 1.0) ** 2, 0.0)
    W = w.sum(1)
    ok = good.sum(1) >= 3
    W = np.where(ok, W, 1.0)
    avg = lambda m: (w * np.where(good, m, 0.0)).sum(1) / W  # noqa: E731
    time = _matrix(t["obs_time_tcb"], np.int64, 0)[keep] / NS_PER_DAY
    psi = np.deg2rad(_matrix(t["scan_pos_angle"], float, np.nan)[keep])
    # average angles as offsets from the transit's first good CCD, so 359/1 deg is safe
    first = psi[np.arange(len(psi)), good.argmax(1)]
    d = np.angle(np.exp(1j * (psi - first[:, None])))
    f = lambda c: t[c].to_numpy().astype(float)[keep]  # noqa: E731
    df = pd.DataFrame({
        "source_id": t["source_id"].to_numpy()[keep],
        "t": avg(time) + np.nan_to_num(f("obs_time_bary_corr")) / NS_PER_DAY - REF_DAYS,
        "eta": avg(x), "err": W ** -0.5, "psi": first + avg(d), "plx": f("parallax_factor_al")})
    return df[ok & np.isfinite(df[["t", "eta", "err", "psi", "plx"]]).all(axis=1)]


def reduce_velocities(t: pa.Table) -> pd.DataFrame:
    """Valid single-lined epoch velocities. obs_time_rv is already barycentric."""
    d = t.select(RV_COLUMNS).to_pandas()
    ok = d.rv_validity_flag.fillna(False).astype(bool) & ~d.rv_assumed_sb2.fillna(False).astype(bool)
    ok &= np.isfinite(d.radial_velocity) & (d.radial_velocity_error > 0)
    d = d[ok]
    return pd.DataFrame({"source_id": d.source_id, "t": d.obs_time_rv - REF_DAYS,
                         "rv": d.radial_velocity.astype(float), "err": d.radial_velocity_error.astype(float)})


def pack(ast: pd.DataFrame, vel: pd.DataFrame, source_id=None) -> Epochs:
    ids = np.unique(ast.source_id) if source_id is None else np.sort(np.asarray(source_id))
    def order(d):
        d = d[d.source_id.isin(ids)].sort_values(["source_id", "t"])
        n = np.bincount(np.searchsorted(ids, d.source_id), minlength=len(ids))
        return d, np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    a, ao = order(ast)
    v, vo = order(vel)
    c = lambda d, k: d[k].to_numpy(float).copy()  # noqa: E731
    return Epochs(ids, ao, *(c(a, k) for k in ("t", "eta", "err", "psi", "plx")), vo, *(c(v, k) for k in ("t", "rv", "err")))


def read_astrometry(path) -> pd.DataFrame:
    f = pq.ParquetFile(path)
    return pd.concat([reduce_astrometry(f.read_row_group(i, columns=AST_COLUMNS)) for i in range(f.num_row_groups)],
                     ignore_index=True)


def read_votable(path) -> pa.Table:
    """A DataLink VOTable for one source, in the same shape as the bulk Parquet files."""
    import warnings
    from astropy.io.votable import parse
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vt = parse(path)
    tab = vt.get_first_table()
    arr = tab.array
    sid = next(int(p.value) for p in tab.params if p.name == "source_id")
    cols = {"source_id": pa.array(np.full(len(arr), sid, dtype=np.int64))}
    for name in arr.dtype.names:
        c = arr[name]
        if name == "source_id":
            continue
        if c.dtype == object:
            cols[name] = pa.array([None if v is None else [None if m else x for x, m in
                                   zip(np.ma.getdata(v).tolist(), np.ma.getmaskarray(v).ravel())] for v in c.data])
        elif c.ndim == 1:
            cols[name] = pa.array(np.ma.getdata(c), mask=np.ma.getmaskarray(c))
    return pa.table(cols)
