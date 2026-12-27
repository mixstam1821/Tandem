//! One star's data and the profiled chi-square for a trial (period, e, phase).
//!
//! Astrometry: eta = five-parameter model + (B X + G Y) sin psi + (A X + F Y) cos psi
//! Velocity:   v   = gamma + C X' + H Y'
//! with X = cos E - e, Y = sqrt(1-e^2) sin E and X', Y' their derivatives with
//! respect to mean anomaly. Given (P, e, phase) all other parameters are linear,
//! so they are eliminated exactly and only three nonlinear parameters are searched.

use crate::linalg::{dot, orthonormalise, project_out, solve_spd};
use std::f64::consts::TAU;

/// Solve Kepler's equation; `m` in radians, any range. Returns (sin E, cos E).
#[inline]
pub fn kepler(m: f64, e: f64) -> (f64, f64) {
    let m = m - TAU * (m / TAU).round();
    if e < 1e-9 {
        return m.sin_cos();
    }
    let mut x = m + 0.85 * e * m.signum();
    // Halley steps from the Danby starter; cubic convergence for all e < 1.
    for _ in 0..12 {
        let (s, c) = x.sin_cos();
        let f = x - e * s - m;
        let f1 = 1.0 - e * c;
        let d = f / (f1 - 0.5 * f * e * s / f1);
        x -= d;
        if d.abs() < 1e-11 {
            break;
        }
    }
    x.sin_cos()
}

/// -2 ln L for Gaussian errors whose common scale is free but at least 1.
/// Equal to chi2 for a good fit, logarithmic for a bad one, so a data set that the
/// orbit cannot describe (jitter, outliers, a third body) cannot dominate the sum.
#[inline]
pub fn deviance(chi2: f64, nu: f64) -> f64 {
    if chi2 <= nu {
        chi2
    } else {
        nu * (1.0 + (chi2 / nu).ln())
    }
}

/// Effective degrees of freedom of a data set after fitting an orbit.
fn dof(n: usize, k: usize) -> f64 {
    n.saturating_sub(k).max(3) as f64
}

pub struct Star {
    // whitened data with the non-orbital model already projected out
    ta: Vec<f64>,
    sw: Vec<f64>, // sin psi / sigma
    cw: Vec<f64>, // cos psi / sigma
    ya: Vec<f64>,
    qa: Vec<Vec<f64>>,
    tv: Vec<f64>,
    wv: Vec<f64>,
    yv: Vec<f64>,
    qv: Vec<Vec<f64>>,
    pub chi2_ast0: f64,
    pub chi2_rv0: f64,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Gain {
    pub ast: f64,
    pub rv: f64,
    /// Log-likelihood gains (2 ln L) with each data set's error scale profiled out.
    pub score_ast: f64,
    pub score_rv: f64,
    /// Thiele-Innes A, B, F, G (mas) and spectroscopic C', H' (km/s)
    pub lin: [f64; 6],
}

/// Which data sets contribute to the objective.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Ast,
    Rv,
    Joint,
}

impl Gain {
    #[inline]
    pub fn total(&self, m: Mode) -> f64 {
        match m {
            Mode::Ast => self.score_ast,
            Mode::Rv => self.score_rv,
            Mode::Joint => self.score_ast + self.score_rv,
        }
    }
}

#[derive(Default)]
pub struct Scratch {
    c: [Vec<f64>; 4],
    xa: Vec<(f64, f64)>,
    xv: Vec<(f64, f64)>,
    ia: Vec<(usize, f64)>,
    iv: Vec<(usize, f64)>,
}
impl Scratch {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Star {
    /// Times in days from the reference epoch; eta/sigma in mas; rv in km/s.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ta: &[f64], eta: &[f64], sa: &[f64], psi: &[f64], plx: &[f64],
        tv: &[f64], rv: &[f64], sv: &[f64],
    ) -> Self {
        let n = ta.len();
        let sw: Vec<f64> = (0..n).map(|i| psi[i].sin() / sa[i]).collect();
        let cw: Vec<f64> = (0..n).map(|i| psi[i].cos() / sa[i]).collect();
        let yr = 365.25;
        let qa = if n > 0 {
            orthonormalise(vec![
                sw.clone(),
                cw.clone(),
                (0..n).map(|i| sw[i] * ta[i] / yr).collect(),
                (0..n).map(|i| cw[i] * ta[i] / yr).collect(),
                (0..n).map(|i| plx[i] / sa[i]).collect(),
            ])
        } else {
            vec![]
        };
        let mut ya: Vec<f64> = (0..n).map(|i| eta[i] / sa[i]).collect();
        project_out(&qa, &mut ya);
        project_out(&qa, &mut ya);
        let wv: Vec<f64> = sv.iter().map(|s| 1.0 / s).collect();
        let qv = if tv.is_empty() { vec![] } else { orthonormalise(vec![wv.clone()]) };
        let mut yv: Vec<f64> = rv.iter().zip(&wv).map(|(v, w)| v * w).collect();
        project_out(&qv, &mut yv);
        project_out(&qv, &mut yv);
        Star {
            chi2_ast0: dot(&ya, &ya),
            chi2_rv0: dot(&yv, &yv),
            ta: ta.to_vec(), sw, cw, ya, qa, tv: tv.to_vec(), wv, yv, qv,
        }
    }

    pub fn baseline(&self) -> f64 {
        let it = self.ta.iter().chain(&self.tv);
        let lo = it.clone().cloned().fold(f64::INFINITY, f64::min);
        let hi = it.cloned().fold(f64::NEG_INFINITY, f64::max);
        hi - lo
    }

    /// Chi-square reduction relative to the no-orbit model at (P, e, phi).
    pub fn gain(&self, p: f64, e: f64, phi: f64, mode: Mode, w: &mut Scratch) -> Gain {
        let mut g = Gain::default();
        let n = TAU / p;
        let b = (1.0 - e * e).sqrt();
        if mode != Mode::Rv && self.has_ast() {
            w.xa.clear();
            w.xa.extend(self.ta.iter().map(|t| {
                let (s, c) = kepler(n * t - phi, e);
                (c - e, b * s)
            }));
            self.fit_ast(w, &mut g);
        }
        if mode != Mode::Ast && self.has_rv() {
            w.xv.clear();
            w.xv.extend(self.tv.iter().map(|t| {
                let (s, c) = kepler(n * t - phi, e);
                let d = 1.0 / (1.0 - e * c);
                (-s * d, b * c * d)
            }));
            self.fit_rv(w, &mut g);
        }
        g
    }

    /// Fast approximate gains at one period for every tabulated phase.
    pub fn gain_table(&self, p: f64, tab: &Table, w: &mut Scratch, mut f: impl FnMut(f64, Gain)) {
        let pos = |t: &f64| {
            let u = (t / p).rem_euclid(1.0) * NTAB as f64;
            let i = u as usize;
            (i % NTAB, u - i as f64)
        };
        w.ia.clear();
        w.ia.extend(self.ta.iter().map(pos));
        w.iv.clear();
        w.iv.extend(self.tv.iter().map(pos));
        for k in 0..NPHI {
            let shift = NTAB - k * (NTAB / NPHI);
            let mut g = Gain::default();
            if self.has_ast() {
                w.xa.clear();
                w.xa.extend(w.ia.iter().map(|&(i, r)| lerp(&tab.pos, i + shift, r)));
                self.fit_ast(w, &mut g);
            }
            if self.has_rv() {
                w.xv.clear();
                w.xv.extend(w.iv.iter().map(|&(i, r)| lerp(&tab.vel, i + shift, r)));
                self.fit_rv(w, &mut g);
            }
            f(TAU * k as f64 / NPHI as f64, g);
        }
    }

    fn has_ast(&self) -> bool {
        self.ta.len() > 9
    }
    fn has_rv(&self) -> bool {
        self.tv.len() > 3
    }

    fn fit_ast(&self, w: &mut Scratch, g: &mut Gain) {
        let m = self.ta.len();
        for c in w.c.iter_mut() {
            c.resize(m, 0.0);
        }
        let [a, b, f, h] = &mut w.c;
        for i in 0..m {
            let (x, y) = w.xa[i];
            a[i] = x * self.cw[i];
            b[i] = x * self.sw[i];
            f[i] = y * self.cw[i];
            h[i] = y * self.sw[i];
        }
        // Q'Q = 1 and ya is orthogonal to Q, so only Gram matrices are needed.
        let mut mat = [[0.0; 4]; 4];
        let mut rhs = [0.0; 4];
        let mut pr = [[0.0; 5]; 4];
        for a in 0..4 {
            for (q, col) in self.qa.iter().enumerate() {
                pr[a][q] = dot(col, &w.c[a]);
            }
            rhs[a] = dot(&self.ya, &w.c[a]);
            for d in 0..=a {
                let mut s = dot(&w.c[a], &w.c[d]);
                for q in 0..5 {
                    s -= pr[a][q] * pr[d][q];
                }
                mat[a][d] = s;
                mat[d][a] = s;
            }
        }
        let (x, gain) = solve_spd(&mat, &rhs);
        g.ast = gain;
        let nu = dof(m, 12);
        g.score_ast = deviance(self.chi2_ast0, nu) - deviance((self.chi2_ast0 - gain).max(0.0), nu);
        g.lin[..4].copy_from_slice(&x);
    }

    fn fit_rv(&self, w: &Scratch, g: &mut Gain) {
        let (mut m11, mut m12, mut m22) = (0.0, 0.0, 0.0);
        let (mut r1, mut r2, mut p1, mut p2) = (0.0, 0.0, 0.0, 0.0);
        let q = &self.qv[0];
        for i in 0..self.tv.len() {
            let (x, y) = (w.xv[i].0 * self.wv[i], w.xv[i].1 * self.wv[i]);
            m11 += x * x;
            m12 += x * y;
            m22 += y * y;
            r1 += x * self.yv[i];
            r2 += y * self.yv[i];
            p1 += x * q[i];
            p2 += y * q[i];
        }
        let m = [[m11 - p1 * p1, m12 - p1 * p2], [m12 - p1 * p2, m22 - p2 * p2]];
        let (x, gain) = solve_spd(&m, &[r1, r2]);
        g.rv = gain;
        let nu = dof(self.tv.len(), 6);
        g.score_rv = deviance(self.chi2_rv0, nu) - deviance((self.chi2_rv0 - gain).max(0.0), nu);
        g.lin[4..].copy_from_slice(&x);
    }
}

pub const NTAB: usize = 1024;
pub const NPHI: usize = 16;

/// Orbit basis tabulated on a uniform mean-anomaly grid (two periods, to avoid wrapping).
pub struct Table {
    pub e: f64,
    pos: Vec<(f64, f64)>,
    vel: Vec<(f64, f64)>,
}

impl Table {
    pub fn new(e: f64) -> Self {
        let b = (1.0 - e * e).sqrt();
        let at = |i: usize| kepler(TAU * i as f64 / NTAB as f64, e);
        Table {
            e,
            pos: (0..=2 * NTAB + 1).map(|i| { let (s, c) = at(i); (c - e, b * s) }).collect(),
            vel: (0..=2 * NTAB + 1).map(|i| { let (s, c) = at(i); let d = 1.0 / (1.0 - e * c); (-s * d, b * c * d) }).collect(),
        }
    }
}

#[inline]
fn lerp(t: &[(f64, f64)], i: usize, r: f64) -> (f64, f64) {
    let (a, b) = (t[i], t[i + 1]);
    (a.0 + r * (b.0 - a.0), a.1 + r * (b.1 - a.1))
}
