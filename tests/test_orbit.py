import numpy as np
import pytest
from helpers import mock
from tandem import orbit
from tandem.search import search


def test_kepler_solves_equation():
    M = np.linspace(-20, 20, 4001)
    for e in (0, .3, .7, .95, .99):
        E = orbit.kepler(M, e)
        r = E - e * np.sin(E) - M
        assert np.abs(np.angle(np.exp(1j * r))).max() < 1e-10


def test_campbell_roundtrip():
    r = np.random.default_rng(1)
    a0, ci, w, W = r.uniform(.1, 5, 500), r.uniform(-.98, .98, 500), r.uniform(0, 2*np.pi, 500), r.uniform(0, 2*np.pi, 500)
    ti = orbit.thiele_innes(a0, ci, w, W)
    b = orbit.campbell(*ti)
    np.testing.assert_allclose(b[0], a0)
    np.testing.assert_allclose(b[1], ci, atol=1e-9)
    np.testing.assert_allclose(orbit.thiele_innes(*b), ti, atol=1e-9)


def test_velocity_is_derivative_of_position():
    """The RV basis must equal dz/dt of the same orbit, including its sign and K."""
    P, e, phi, a1, si, w = 300., .5, 1.1, 1.3, .8, .7
    t = np.linspace(-400, 400, 200)
    z = lambda t: a1 * si * (np.sin(w) * orbit.basis(t, P, e, phi)[0] + np.cos(w) * orbit.basis(t, P, e, phi)[1])
    num = (z(t + 1e-3) - z(t - 1e-3)) / 2e-3 * orbit.AU_KMS_DAY
    _, v = orbit.orbit_signal(t, t * 0, t, P, e, phi, 1, 0, w, 0, orbit.predicted_K(a1, si, P, e))
    np.testing.assert_allclose(v, num, rtol=1e-5, atol=1e-5)


def test_earth_reflex_units():
    # Jupiter: a1 sin i = 0.00495 au at 4332.6 d moves the Sun at 12.5 m/s
    assert orbit.predicted_K(0.00495, 1, 4332.6, 0.048) * 1e3 == pytest.approx(12.45, abs=.1)


def test_rust_gain_matches_full_least_squares():
    ep = mock(1, 3, P=200, e=.4, phi=1, a0=.3, cosi=.3, w=1, W=2, K=6)
    d = search(ep).iloc[0]
    ta, eta, sa, psi, plx = ep.ast(0)
    X, Y, _, _ = orbit.basis(ta, d.joint_period, d.joint_e, d.joint_phi)
    s, c, y = np.sin(psi), np.cos(psi), ta / 365.25
    L5 = np.c_[s, c, y * s, y * c, plx] / sa[:, None]
    L9 = np.c_[L5, np.c_[X * c, X * s, Y * c, Y * s] / sa[:, None]]
    chi = lambda L: np.sum((eta / sa - L @ np.linalg.lstsq(L, eta / sa, rcond=None)[0]) ** 2)
    assert chi(L5) == pytest.approx(d.chi2_ast0, rel=1e-8)
    assert chi(L5) - chi(L9) == pytest.approx(d.joint_gain_ast, rel=1e-8)


def deviance(chi2, nu):
    return chi2 if chi2 <= nu else nu * (1 + np.log(chi2 / nu))


def deviance_at(ep, i, P, e, phi):
    """Independent -2 ln L (free error scale >= 1) of both data sets at a fixed orbit shape, by plain least squares."""
    ta, eta, sa, psi, plx = ep.ast(i)
    tv, rv, sv = ep.vel(i)
    X, Y, _, _ = orbit.basis(ta, P, e, phi)
    _, _, dX, dY = orbit.basis(tv, P, e, phi)
    s, c = np.sin(psi), np.cos(psi)
    La = np.c_[s, c, ta * s / 365.25, ta * c / 365.25, plx, X * c, X * s, Y * c, Y * s] / sa[:, None]
    Lv = np.c_[np.ones_like(tv), dX, dY] / sv[:, None]
    chi = lambda L, y: np.sum((y - L @ np.linalg.lstsq(L, y, rcond=None)[0]) ** 2)
    return deviance(chi(La, eta / sa), len(ta) - 12) + deviance(chi(Lv, rv / sv), len(tv) - 6)


@pytest.mark.parametrize("P,e", [(20, .0), (90, .3), (400, .6), (1200, .85), (3000, .3)])
def test_search_never_worse_than_truth(P, e):
    """A global search must fit at least as well as the true orbit, for every star."""
    ep = mock(60, 5, P=P, e=e, phi=2, a0=.5, cosi=.3, w=1, W=2, K=12)
    d = search(ep)
    truth = np.array([deviance_at(ep, i, P, e, 2.) for i in range(len(ep))])
    null = np.array([deviance(a, 48) + deviance(v, 19) for a, v in zip(d.chi2_ast0, d.chi2_rv0)])
    found = null - d.S_joint.to_numpy()
    assert (found <= truth + .1).all(), (found - truth).max()
    if P < 1000:
        assert (np.abs(d.joint_period / P - 1) < .01).all()


def test_joint_beats_each_alone_below_threshold():
    d = search(mock(100, 6, P=150, e=.2, phi=2, a0=.085, cosi=.3, w=1, W=2, K=1.6))
    ok = {m: (np.abs(d[f"{m}_period"] / 150 - 1) < .03).mean() for m in ("ast", "rv", "joint")}
    assert ok["joint"] > max(ok["ast"], ok["rv"]) + .1, ok


def test_joint_objective_is_bounded_by_separate_optima():
    d = search(mock(60, 7, P=80, e=.3, phi=2, a0=.1, cosi=.3, w=1, W=2, K=2))
    assert (d.S_joint <= d.S_ast + d.S_rv + .5).all()
    assert (d.S_joint >= d.ast_score_ast + d.ast_score_rv - .5).all()


def test_constrained_fit_recovers_truth_and_errors():
    ep = mock(40, 8, P=250, e=.4, phi=2, a0=.6, cosi=.4, w=1, W=2, K=9)
    d = search(ep)
    f = [orbit.constrained_fit(ep.ast(i), ep.vel(i), r.joint_period, r.joint_e, r.joint_phi,
                               [r[f"joint_{c}"] for c in "ABFGCH"]) for i, r in d.iterrows()]
    for k, truth in dict(period=250, e=.4, a0_mas=.6, K=9, parallax=4, gamma=30, incl_deg=np.degrees(np.arccos(.4))).items():
        z = np.array([(x[k] - truth) / x[f"{k}_err"] for x in f])
        assert abs(np.median(z)) < .6 and .6 < z.std() < 1.6, (k, np.median(z), z.std())
    assert .8 < np.mean([x["chi2"] / x["dof"] for x in f]) < 1.2


def test_bad_velocities_cannot_hijack_a_clear_astrometric_orbit():
    """Velocities from an unrelated short orbit (a triple) must not move the astrometric period."""
    a = mock(40, 9, P=700, e=.3, phi=2, a0=.6, cosi=.3, w=1, W=2, K=0)
    v = mock(40, 9, P=6.5, e=0., phi=2, a0=0, cosi=.3, w=1, W=2, K=8)
    a.rv = v.rv
    d = search(a)
    assert (np.abs(d.joint_period / 700 - 1) < .05).mean() > .9
    assert (d.conflict > 30).mean() > .9
