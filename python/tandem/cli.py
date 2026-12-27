"""tandem run REGION: raw DR4 files -> calibrated survey, controls, vetted orbit catalogue."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import catalog, pipeline, vet
from .reduce import Epochs
from .search import search

N_SWAP = 2


class Region:
    def __init__(self, root: Path, name: str, force=False):
        self.raw, self.name, self.force = root / "data/raw" / name, name, force
        self.cache, self.out = root / "data/cache", root / "results"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(exist_ok=True)

    def table(self, stage, make) -> pd.DataFrame:
        p = self.cache / f"{self.name}_{stage}.parquet"
        if p.exists() and not self.force:
            return pd.read_parquet(p)
        t = time.time()
        d = make()
        d.to_parquet(p)
        print(f"  {stage}: {len(d)} rows in {time.time() - t:.0f} s", flush=True)
        return d

    def data(self) -> tuple[Epochs, pd.DataFrame]:
        e, s = self.cache / f"{self.name}_cal.npz", self.cache / f"{self.name}_srccal.parquet"
        if self.force or not (e.exists() and s.exists()):
            ep, src = pipeline.calibrate(*pipeline.ingest(self.raw))
            ep.save(e)
            src.to_parquet(s)
        return Epochs.load(e), pd.read_parquet(s)

    def controls(self, ep, src):
        """Survey plus its three control samples, each a full blind search."""
        q = pipeline.quiet(src)
        eq, sq = ep.take(q), src.iloc[q].reset_index(drop=True)

        def swap(k):
            p = pipeline.swap_partners(ep, src, np.random.default_rng([7, k]))
            return search(ep.take(np.arange(len(ep)), p)).assign(rv_from=ep.source_id[p])

        def injected():
            e, tr = pipeline.inject(eq, sq, np.random.default_rng(42))
            return pd.concat([search(e), tr.drop(columns="source_id").add_prefix("true_")], axis=1)

        def noise():
            return pd.concat([search(pipeline.shuffled(eq, np.random.default_rng([1, k]))) for k in range(2)], ignore_index=True)
        by = src.set_index("source_id")
        feat = lambda d: vet.features(d, by.loc[d.source_id])  # noqa: E731
        return (feat(self.table("survey", lambda: search(ep))),
                feat(self.table("swaps", lambda: pd.concat([swap(k) for k in range(N_SWAP)], ignore_index=True))),
                feat(self.table("injected", injected)), feat(self.table("noise", noise)))


def benchmark(inj: pd.DataFrame, null: pd.DataFrame) -> dict:
    """Recovery of injected orbits (correct period within 5%) at matched false-alarm rate."""
    near = lambda p: (np.abs(p / inj.true_P - 1) < .05).to_numpy()  # noqa: E731
    strong = pd.Series(np.where(inj.S_ast >= inj.S_rv, inj.ast_period, inj.rv_period))
    sep, com = near(strong), near(pd.Series(vet.commit_period(inj)))
    out = {}
    for f in (.01, .001):
        r = {"astrometry only": (inj.S_ast > null.S_ast.quantile(1 - f)) & near(inj.ast_period),
             "velocities only": (inj.S_rv > null.S_rv.quantile(1 - f)) & near(inj.rv_period),
             "either": ((inj.S_ast > null.S_ast.quantile(1 - f / 2)) | (inj.S_rv > null.S_rv.quantile(1 - f / 2))) & sep,
             "joint, plain threshold": (inj.S_joint > null.S_joint.quantile(1 - f)) & near(inj.joint_period)}
        for n, cols, ok in (("learned, separate features", vet.SEPARATE, sep), ("learned, joint features", vet.SEPARATE + vet.JOINT, com)):
            p, z = vet.cross_scores(inj, null, cols)
            r[n] = (p > np.quantile(z, 1 - f)) & ok
        a, b = r["learned, joint features"], r["either"]
        rng = np.random.default_rng(0)
        d = np.asarray(a, float) - np.asarray(b, float)
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        out[str(f)] = {k: float(np.mean(v)) for k, v in r.items()} | {"gain over either, 95% interval": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
    return out


def run(root: Path, name: str, max_fap=3e-4, force=False) -> dict:
    t0 = time.time()
    R = Region(root, name, force)
    ep, src = R.data()
    print(f"region {name}: {len(ep)} stars, {len(ep.ta)} astrometric and {len(ep.tv)} velocity epochs", flush=True)
    sv, sw, inj, null = R.controls(ep, src)
    good = np.abs(inj.joint_period / inj.true_P - 1) < .05
    si, sn, ss = vet.coincidence_scores(inj, good, sw, sv)
    sv = sv.assign(coinc=ss, fap=vet.fap(sn, ss))
    f = catalog.mark_published(catalog.fit_candidates(ep, src, sv, max_fap), R.raw)
    f = catalog.mark_dr3(f, root / "data/raw/dr3_nss_two_body_orbit.parquet")
    f = f.sort_values("S_min", ascending=False)
    f.to_csv(R.out / f"{name}_orbits.csv", index=False, float_format="%.6g")
    tr = catalog.triples(sv)
    tr.to_csv(R.out / f"{name}_triples.csv", index=False, float_format="%.6g")
    known = f[~f.new & (f.esa_period < 2000)]
    s = {"region": name, "stars": len(ep), "swap_controls": len(sn), "max_fap": max_fap,
         "expected_false": max_fap * len(ep), "orbits": len(f), "in_esa_tables": int((~f.new).sum()), "of_which_dr3_only": int((f.esa_period.isna() & f.dr3_period.notna()).sum()),
         "period_agreement_with_esa": float((np.abs(known.period / known.esa_period - 1) < .05).mean()),
         "new": int(f.new.sum()), "new_grade_A": int((f.new & (f.grade == "A")).sum()), "triple_candidates": len(tr),
         "injected_orbits_confirmed_joint": float((vet.fap(sn, si) < max_fap).mean()), "benchmark": benchmark(inj, null),
         "seconds": round(time.time() - t0)}
    (R.out / f"{name}_summary.json").write_text(json.dumps(s, indent=1))
    return s


def main(argv=None):
    a = argparse.ArgumentParser(prog="tandem", description=__doc__)
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process a downloaded region")
    r.add_argument("region")
    r.add_argument("--root", type=Path, default=Path.cwd())
    r.add_argument("--max-fap", type=float, default=3e-4)
    r.add_argument("--force", action="store_true", help="ignore cached stages")
    o = a.parse_args(argv)
    print(json.dumps(run(o.root, o.region, o.max_fap, o.force), indent=1))


if __name__ == "__main__":
    main()
