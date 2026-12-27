"""Gaia BH3 from the raw DR4 epoch files: no prior knowledge of the orbit is used."""
from pathlib import Path

import numpy as np
import pytest
from tandem.orbit import companion_mass, constrained_fit
from tandem.reduce import pack, read_votable, reduce_astrometry, reduce_velocities
from tandem.search import search

D = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def bh3():
    return pack(reduce_astrometry(read_votable(D / "bh3_astrometry.xml")), reduce_velocities(read_votable(D / "bh3_rv.xml")))


def test_bh3_is_a_black_hole(bh3):
    r = search(bh3, pmin=10, pmax=8000).iloc[0]
    f = constrained_fit(bh3.ast(0), bh3.vel(0), r.joint_period, r.joint_e, r.joint_phi, [r[f"joint_{c}"] for c in "ABFGCH"])
    # Published (Gaia Collaboration, Panuzzo et al. 2024): P=4253.1 d, e=0.7291, i=110.6, M_BH=32.7
    assert f["period"] == pytest.approx(4253, rel=.05)
    assert f["e"] == pytest.approx(.729, abs=.01)
    assert f["incl_deg"] == pytest.approx(110.6, abs=.5)
    assert f["darkness"] == pytest.approx(1, abs=.05)
    assert companion_mass(f["fm_ast"], .76) == pytest.approx(32.7, abs=2.5)


def test_velocity_times_are_barycentric(bh3):
    """RVS observes ~1 min after the astrometric field, so matched transits must differ by ~63 s."""
    dt = (bh3.tv[:, None] - bh3.ta[None, :]) * 86400
    near = dt[np.arange(len(bh3.tv)), np.abs(dt).argmin(1)]
    near = near[np.abs(near) < 600]
    assert len(near) > 8 and np.all((near > 30) & (near < 90)), near
