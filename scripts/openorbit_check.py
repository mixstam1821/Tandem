"""Would OpenOrbit v2.4 (astrometry only) accept our new grade-A orbits?
Needs a separate environment with: pip install "gaiamock==1.1.0" pandas pyarrow
Its transit-level template test is skipped, as our cache does not keep transit ids."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gaiamock.dr4 as D4, numpy as np, pandas as pd, pyarrow.parquet as pq

R = Path(__file__).resolve().parent.parent

def one(a):
    s, t, psi, plx, eta, err, g, bp, b, m = a
    r = D4.fit_catalog_solution(t / 365.25, psi, plx, eta, err, g, bp, b, source_id=int(s), ipd_frac_multi_peak=m)
    return dict(source_id=s, openorbit_accepts=bool(r["in_catalog"]), openorbit_period=r.get("period_days"))

if __name__ == "__main__":
    jobs, ours = [], []
    for n in sys.argv[1:]:
        z = np.load(R / f"data/cache/{n}_cal.npz")
        f = pd.read_csv(R / f"results/{n}_orbits.csv"); f = f[f.new & (f.grade == "A")]; ours.append(f[["source_id", "period"]])
        src = pd.read_parquet(R / f"data/cache/{n}_srccal.parquet").set_index("source_id")
        g = pq.read_table(R / f"data/raw/{n}/GaiaSourceWithRv_{n}_001_001.parquet", columns=["source_id", "phot_g_mean_mag", "bp_rp", "tentative_parallax_bias", "ipd_frac_multi_peak"]).to_pandas().set_index("source_id")
        for s in f.source_id:
            i = np.searchsorted(z["source_id"], s); q = slice(z["aoff"][i], z["aoff"][i + 1]); r = g.loc[s]
            jobs.append((s, z["ta"][q], z["psi"][q], z["plx"][q], z["eta"][q], z["sa"][q] / src.k_ast[s], *map(float, r)))  # formal errors
    with ProcessPoolExecutor(6) as ex:
        o = pd.DataFrame(list(ex.map(one, jobs))).merge(pd.concat(ours), on="source_id")
    o["same_period"] = np.abs(o.openorbit_period / o.period - 1) < .05
    o.to_csv(R / "results/openorbit_check.csv", index=False, float_format="%.6g")
    print(o.to_string(index=False)); print(o.groupby(["openorbit_accepts", "same_period"]).size())
