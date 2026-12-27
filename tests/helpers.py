import numpy as np
from tandem.orbit import orbit_signal
from tandem.reduce import Epochs


def mock(n=20, seed=0, n_ast=60, n_rv=25, sa=0.08, sv=1.0, **orbit):
    """Noisy stars, optionally all carrying the same orbit; returns packed epochs."""
    r = np.random.default_rng(seed)
    ta = np.sort(r.uniform(-1000, 1000, (n, n_ast)), 1).ravel()
    psi = r.uniform(0, 2 * np.pi, ta.size)
    plx = r.uniform(-0.7, 0.7, ta.size)
    tv = np.sort(r.uniform(-1000, 1000, (n, n_rv)), 1).ravel()
    eta = 3 * np.sin(psi) + 2 * np.cos(psi) + ta / 365.25 * (5 * np.sin(psi) - 4 * np.cos(psi)) + 4 * plx
    eta = eta + r.normal(0, sa, ta.size)
    rv = 30 + r.normal(0, sv, tv.size)
    if orbit:
        d, v = orbit_signal(ta, psi, tv, *(orbit[k] for k in ("P", "e", "phi", "a0", "cosi", "w", "W", "K")))
        eta, rv = eta + d, rv + v
    return Epochs(np.arange(n), np.arange(0, ta.size + 1, n_ast), ta, eta, np.full(ta.size, sa), psi, plx,
                  np.arange(0, tv.size + 1, n_rv), tv, rv, np.full(tv.size, sv))
