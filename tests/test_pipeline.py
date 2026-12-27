import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from helpers import mock
from tandem import catalog, pipeline, vet
from tandem.reduce import pack, reduce_astrometry
from tandem.search import search


def src_for(ep, plx=4.):
    n = len(ep)
    return pd.DataFrame(dict(source_id=ep.source_id, parallax=plx, parallax_error=.02, phot_g_mean_mag=np.linspace(10, 14, n),
                             bp_rp=.8, ag=0., grvs_mag=np.linspace(9, 13, n)))


def test_swap_moves_only_velocities_and_never_self():
    ep = mock(50, 1)
    p = pipeline.swap_partners(ep, src_for(ep), np.random.default_rng(0))
    assert (p != np.arange(50)).all()
    s = ep.take(np.arange(50), p)
    np.testing.assert_array_equal(s.eta, ep.eta)
    np.testing.assert_array_equal(s.vel(7)[1], ep.vel(p[7])[1])


def test_shuffle_destroys_orbits():
    ep = mock(40, 2, P=150, e=.2, phi=2, a0=.5, cosi=.3, w=1, W=2, K=9)
    a, b = search(ep), search(pipeline.shuffled(ep, np.random.default_rng(0)))
    assert a.S_joint.median() > 4 * b.S_joint.median()


def test_calibration_recovers_misreported_errors():
    ep = mock(600, 3)
    ep.sa = ep.sa / 1.5
    ep.sv = ep.sv * 2
    new, s = pipeline.calibrate(ep, src_for(ep))
    assert np.median(new.sa) == pytest.approx(.08, rel=.05)
    assert np.median(new.sv) == pytest.approx(1., rel=.07)


def test_injection_is_dark_consistent():
    """An injected dark companion must be measured as dark (a0 = a1), a diluted one as not."""
    ep = mock(300, 4, sa=.02, sv=.05)
    e, t = pipeline.inject(ep, src_for(ep), np.random.default_rng(1), pmin=50, pmax=900)
    f = vet.features(search(e), src_for(ep))
    ok = ((np.abs(f.joint_period / t.P - 1) < .01) & (t.a0 > .5) & (t.K > 2) & (np.abs(t.cosi) < .8)).to_numpy()
    assert ok.sum() > 40
    np.testing.assert_allclose(np.median(10 ** -f.lg_K_ratio[ok] / t.dilution[ok]), 1, atol=.05)


def test_fap_is_conservative():
    assert vet.fap(np.arange(99.), np.array([1000.]))[0] == pytest.approx(.01)
    assert vet.fap(np.arange(99.), np.array([-1.]))[0] == 1


def test_reduction_rejects_bad_ccds_and_transits():
    def tab(**k):
        d = dict(source_id=[1], obs_time_tcb=[[0] * 10], obs_time_bary_corr=[0.], scan_pos_angle=[[359.9] * 5 + [.1] * 5],
                 parallax_factor_al=[.5], centroid_pos_al=[[99.] + [1.] * 9], centroid_pos_error_al=[[.1] * 10],
                 used_by_agis_al=[[True] * 10], ccd_proc_flags=[[0] * 10], multipeak=[False], blended=[False])
        return pa.table(d | k)
    r = reduce_astrometry(tab()).iloc[0]
    assert r.eta == pytest.approx(1) and r.err == pytest.approx(.1 / 3)  # sky mapper ignored
    assert abs(np.angle(np.exp(1j * r.psi))) < np.deg2rad(.11)           # no 0/360 wrap error
    assert len(reduce_astrometry(tab(blended=[True]))) == 0
    assert len(reduce_astrometry(tab(ccd_proc_flags=[[0x40] * 8 + [0, 0]]))) == 0
    bad = tab(centroid_pos_al=[[1.] * 9 + [50.]])
    assert reduce_astrometry(bad).iloc[0].eta == pytest.approx(1)
    nul = tab(centroid_pos_al=[[1.] * 9 + [None]])
    assert np.isfinite(reduce_astrometry(nul).iloc[0].eta)


def test_missing_catalogue_is_an_error_not_a_discovery(tmp_path):
    with pytest.raises(FileNotFoundError):
        catalog.published(tmp_path)


def test_pack_orders_epochs():
    a = pd.DataFrame(dict(source_id=[2, 1, 2], t=[5., 1., 3.], eta=[1., 2., 3.], err=1., psi=0., plx=0.))
    v = pd.DataFrame(dict(source_id=[2], t=[0.], rv=[1.], err=[1.]))
    e = pack(a, v)
    assert e.aoff.tolist() == [0, 1, 3] and e.eta.tolist() == [2, 3, 1] and e.voff.tolist() == [0, 0, 1]


def test_dr3_match_uses_position(tmp_path):
    t = tmp_path / "d.parquet"
    pd.DataFrame(dict(source_id=[9], ra=[50.], dec=[10.], period=[77.])).to_parquet(t)
    f = catalog.mark_dr3(pd.DataFrame(dict(ra=[50., 50.], dec=[10. + .5 / 3600, 10.01], new=True)), t)
    assert f.new.tolist() == [False, True] and f.dr3_period.iloc[0] == 77
