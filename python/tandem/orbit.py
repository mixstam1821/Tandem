"""Keplerian physics: element conversion, forward model, and the constrained joint fit."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares

AU_KMS_DAY = 149597870.7 / 86400.0  # one au/day in km/s
YEAR = 365.25


def kepler(M, e):
    M = np.asarray(M, float)
    M = M - 2 * np.pi * np.round(M / (2 * np.pi))
    E = M + 0.85 * e * np.sign(M)
    for _ in range(20):
        f, f1 = E - e * np.sin(E) - M, 1 - e * np.cos(E)
        E = E - f / (f1 - 0.5 * f * e * np.sin(E) / f1)
    return E


def basis(t, P, e, phi):
    """X, Y and their derivatives with respect to mean anomaly."""
    E = kepler(2 * np.pi * np.asarray(t) / P - phi, e)
    b, s, c = np.sqrt(1 - e * e), np.sin(E), np.cos(E)
    return c - e, b * s, -s / (1 - e * c), b * c / (1 - e * c)


def campbell(A, B, F, G):
    """Thiele-Innes -> a0, cos i, omega, Omega (omega, Omega defined modulo pi together)."""
    A, B, F, G = map(np.asarray, (A, B, F, G))
    u, v = (A * A + B * B + F * F + G * G) / 2, A * G - B * F
    a0 = np.sqrt(u + np.sqrt(np.maximum(u * u - v * v, 0)))
    cosi = np.clip(v / a0**2, -1, 1)
    p, m = np.arctan2(B - F, A + G), np.arctan2(-B - F, A - G)
    return a0, cosi, np.mod((p + m) / 2, 2 * np.pi), np.mod((p - m) / 2, 2 * np.pi)


def thiele_innes(a0, cosi, w, W):
    cw, sw, cW, sW = np.cos(w), np.sin(w), np.cos(W), np.sin(W)
    return (a0 * (cw * cW - sw * sW * cosi), a0 * (cw * sW + sw * cW * cosi),
            a0 * (-sw * cW - cw * sW * cosi), a0 * (-sw * sW + cw * cW * cosi))


def rv_elements(C, H, e):
    """Linear RV coefficients -> semi-amplitude K (km/s) and argument of periastron."""
    return np.hypot(C, H) / np.sqrt(1 - np.asarray(e) ** 2), np.mod(np.arctan2(C, H), 2 * np.pi)


def a1_sini_au(K, P, e):
    return K * P * np.sqrt(1 - np.asarray(e) ** 2) / (2 * np.pi * AU_KMS_DAY)


def predicted_K(a0_au, sini, P, e):
    """RV semi-amplitude if the companion emits no light (photocentre = star)."""
    return 2 * np.pi * AU_KMS_DAY * a0_au * sini / (P * np.sqrt(1 - np.asarray(e) ** 2))


def companion_mass(fm, m1):
    """Solve m2^3/(m1+m2)^2 = fm for m2 (solar masses)."""
    if not (np.isfinite(fm) and fm > 0 and m1 > 0):
        return np.nan
    return brentq(lambda m: m**3 / (m1 + m) ** 2 - fm, 0, 10 * (fm + m1 + 1))


def orbit_signal(ta, psi, tv, P, e, phi, a0_mas, cosi, w, W, K):
    """Along-scan displacement (mas) and velocity (km/s) of an orbit."""
    A, B, F, G = thiele_innes(a0_mas, cosi, w, W)
    X, Y, _, _ = basis(ta, P, e, phi)
    _, _, dX, dY = basis(tv, P, e, phi)
    return ((B * X + G * Y) * np.sin(psi) + (A * X + F * Y) * np.cos(psi),
            K * np.sqrt(1 - e * e) * (np.sin(w) * dX + np.cos(w) * dY))


PHYS = ["period", "ecosphi", "esinphi", "a0", "cosi", "omega", "Omega", "K"]


def constrained_fit(ast, vel, P, e, phi, lin):
    """Physical joint fit: one shared omega for both data sets (one fewer d.o.f. than the search).

    Returns best parameters, uncertainties, chi2, and derived a1/a0 light-dilution ratio
    `darkness` = a0[au] / a1[au]; 1 means all light comes from the star that moves.
    """
    ta, eta, sa, psi, plx = ast
    tv, rv, sv = vel
    a0, cosi, w_ast, W = campbell(*lin[:4])
    K, w_rv = rv_elements(lin[4], lin[5], e)
    if np.cos(w_ast - w_rv) < 0:  # astrometry leaves (omega, Omega) ambiguous by pi; RVs decide
        w_ast, W = w_ast + np.pi, W + np.pi
    nA, nV = len(ta), len(tv)
    L = np.zeros((nA + nV, 6))
    L[:nA, :5] = np.c_[np.sin(psi), np.cos(psi), np.sin(psi) * ta / YEAR, np.cos(psi) * ta / YEAR, plx] / sa[:, None]
    L[nA:, 5] = 1 / sv
    y = np.r_[eta / sa, rv / sv]
    scale = np.linalg.norm(L, axis=0)
    Q, _ = np.linalg.qr(L / scale)

    def model(x):
        ee = min(np.hypot(x[1], x[2]), 0.99)
        d, v = orbit_signal(ta, psi, tv, x[0] * P, ee, np.arctan2(x[2], x[1]), x[3] * a0, np.tanh(x[4]), x[5], x[6], x[7] * K)
        return np.r_[d / sa, v / sv]

    def resid(x):
        r = y - model(x)
        return r - Q @ (Q.T @ r)

    best = None
    for w0 in (w_ast, w_ast + 0.5 * np.angle(np.exp(1j * (w_rv - w_ast))), w_rv):
        x0 = [1, e * np.cos(phi), e * np.sin(phi), 1, np.arctanh(np.clip(cosi, -0.995, 0.995)), w0, W + (w_ast - w0) * np.sign(cosi or 1), 1]
        r = least_squares(resid, x0, bounds=([.7, -.97, -.97, 0, -6, -np.inf, -np.inf, 0], [1.4, .97, .97, 20, 6, np.inf, np.inf, 20]),
                          x_scale=[.01, .1, .1, .1, .2, .2, .2, .1], max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    rm = y - model(x)
    beta = (np.linalg.lstsq(L / scale, rm, rcond=None)[0]) / scale
    # full covariance: nonlinear block (finite differences) + linear block
    J = np.zeros((len(y), 14))
    for k in range(8):
        h = 1e-5
        dx = np.zeros(8)
        dx[k] = h
        J[:, k] = (model(x + dx) - model(x - dx)) / (2 * h)
    J[:, 8:] = L / scale
    cov = np.linalg.pinv(J.T @ J)
    D = np.ones(14)
    D[8:] = 1 / scale
    cov = cov * D[:, None] * D[None, :]

    def derive(z):
        Pz, ez = z[0] * P, min(np.hypot(z[1], z[2]), 0.99)
        a0z, ciz, Kz, par = z[3] * a0, np.tanh(z[4]), z[7] * K, z[12]
        siz = np.sqrt(1 - ciz**2)
        a0au = a0z / par
        a1au = a1_sini_au(Kz, Pz, ez) / siz
        return np.array([Pz, ez, a0z, np.degrees(np.arccos(ciz)), Kz, par, z[13], a0au, a1au, a0au / a1au,
                         a1au**3 / (Pz / YEAR) ** 2, a0au**3 / (Pz / YEAR) ** 2])
    names = ["period", "e", "a0_mas", "incl_deg", "K", "parallax", "gamma", "a0_au", "a1_au", "darkness", "fm_spec", "fm_ast"]
    z = np.r_[x, beta]
    val = derive(z)
    Jd = np.zeros((len(val), 14))
    for k in range(14):
        h = 1e-4 * max(np.sqrt(cov[k, k]), 1e-9)
        d = np.zeros(14)
        d[k] = h
        Jd[:, k] = (derive(z + d) - derive(z - d)) / (2 * h)
    err = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Jd, cov, Jd), 0))
    out = dict(zip(names, val)) | {f"{n}_err": s for n, s in zip(names, err)}
    out |= {"chi2": 2 * best.cost, "omega": np.mod(x[5], 2 * np.pi), "Omega": np.mod(x[6], 2 * np.pi),
            "phi": np.mod(np.arctan2(x[2], x[1]), 2 * np.pi), "dof": len(y) - 14}
    return out
