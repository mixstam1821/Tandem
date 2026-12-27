//! Global search: circular periodogram -> eccentric grid -> Nelder-Mead polish.
//! One periodogram pass serves the astrometry-only, RV-only and joint searches,
//! so the three are always compared on an identical grid.

use crate::orbit::{Gain, Mode, Scratch, Star, Table};
use std::sync::LazyLock;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub pmin: f64,
    pub pmax: f64,
    pub oversample: f64,
    pub n_peaks: usize,
    pub emax: f64,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Fit {
    pub period: f64,
    pub e: f64,
    pub phi: f64,
    pub gain: Gain,
}

pub fn frequency_grid(cfg: &Config, baseline: f64) -> Vec<f64> {
    let df = 1.0 / (cfg.oversample * baseline.max(1.0));
    let (lo, hi) = (1.0 / cfg.pmax, 1.0 / cfg.pmin);
    // Uniform in frequency, but never coarser than 4% in period at the long end.
    let mut f = vec![lo];
    while *f.last().unwrap() < hi {
        let x = *f.last().unwrap();
        f.push(x + df.min(0.04 * x));
    }
    f
}

static TABLES: LazyLock<Vec<Table>> = LazyLock::new(|| [0.2, 0.4, 0.6, 0.8, 0.92].map(Table::new).into());
const MODES: [Mode; 3] = [Mode::Ast, Mode::Rv, Mode::Joint];
type Start = (f64, [f64; 3]);

pub fn search(star: &Star, cfg: &Config) -> [Fit; 3] {
    let mut w = Scratch::new();
    let base = star.baseline();
    let freqs = frequency_grid(cfg, base);
    let pg: Vec<Gain> = freqs.iter().map(|f| star.gain(1.0 / f, 0.0, 0.0, Mode::Joint, &mut w)).collect();
    let val = |i: usize, m: Mode| pg[i].total(m);
    let n = freqs.len();
    let peaks: [Vec<usize>; 3] = MODES.map(|m| {
        let mut p: Vec<usize> = (0..n)
            .filter(|&i| (i == 0 || val(i, m) >= val(i - 1, m)) && (i + 1 == n || val(i, m) > val(i + 1, m)))
            .collect();
        p.sort_by(|&a, &b| val(b, m).total_cmp(&val(a, m)));
        p.truncate(cfg.n_peaks);
        p
    });
    let mut starts: [Vec<Start>; 3] = std::array::from_fn(|k| {
        peaks[k].iter().map(|&i| (val(i, MODES[k]), [freqs[i], 0.0, 0.0])).collect()
    });
    // Candidate frequencies for eccentric orbits: the peaks, their neighbours, and
    // sub-harmonics (an eccentric orbit can peak at P/2 or P/3 in the circular scan).
    let mut cand: Vec<f64> = Vec::new();
    for p in &peaks {
        for (r, &i) in p.iter().enumerate() {
            cand.push(freqs[i]);
            if r < 4 {
                cand.extend([freqs[i] - 0.5 / base, freqs[i] + 0.5 / base, freqs[i] / 2.0, freqs[i] / 3.0]);
            }
        }
    }
    let mut p = base / 3.0;
    while p < cfg.pmax {
        cand.push(1.0 / p);
        p *= 1.15;
    }
    cand.retain(|&f| f >= 1.0 / cfg.pmax && f <= 1.0 / cfg.pmin);
    cand.sort_by(f64::total_cmp);
    cand.dedup_by(|a, b| (*a - *b).abs() < 0.05 / base && (*a - *b).abs() < 0.02 * *b);
    for f in cand {
        let mut best = [(f64::NEG_INFINITY, [0.0; 3]); 3];
        for t in TABLES.iter().filter(|t| t.e <= cfg.emax) {
            star.gain_table(1.0 / f, t, &mut w, |phi, g| {
                for k in 0..3 {
                    let v = g.total(MODES[k]);
                    if v > best[k].0 {
                        best[k] = (v, [f, t.e * phi.cos(), t.e * phi.sin()]);
                    }
                }
            });
        }
        for k in 0..3 {
            if best[k].0.is_finite() {
                starts[k].push(best[k]);
            }
        }
    }
    let mut out = [Fit::default(); 3];
    // Joint last: it also starts from the astrometry-only and RV-only solutions.
    for k in 0..3 {
        let mut s = std::mem::take(&mut starts[k]);
        s.sort_by(|a, b| b.0.total_cmp(&a.0));
        s.truncate(8);
        if k == 2 {
            let x = |f: &Fit| [1.0 / f.period, f.e * f.phi.cos(), f.e * f.phi.sin()];
            s.extend([(0.0, x(&out[0])), (0.0, x(&out[1]))]);
        }
        out[k] = polish(star, cfg, base, &s, MODES[k], &mut w);
    }
    out
}

fn polish(star: &Star, cfg: &Config, base: f64, starts: &[Start], mode: Mode, w: &mut Scratch) -> Fit {
    let mut best = (f64::NEG_INFINITY, [1.0 / cfg.pmax, 0.0, 0.0]);
    for (_, x0) in starts {
        let r = nelder_mead(star, cfg, base, *x0, mode, w);
        if r.0 > best.0 {
            best = r;
        }
    }
    // Restart once from the winner: cheap insurance against a collapsed simplex.
    let r = nelder_mead(star, cfg, base, best.1, mode, w);
    if r.0 > best.0 {
        best = r;
    }
    let [f, h, k] = best.1;
    let (p, e) = (1.0 / f, h.hypot(k));
    let phi = k.atan2(h).rem_euclid(TAU);
    // Evaluate both data sets at the solution, whichever were used to find it.
    Fit { period: p, e, phi, gain: star.gain(p, e, phi, Mode::Joint, w) }
}

/// Maximise the gain over (frequency, e cos phi, e sin phi).
pub fn nelder_mead(star: &Star, cfg: &Config, base: f64, x0: [f64; 3], mode: Mode, w: &mut Scratch) -> (f64, [f64; 3]) {
    let (flo, fhi) = (1.0 / cfg.pmax, 1.0 / cfg.pmin);
    let mut f = |x: &[f64; 3]| -> f64 {
        let e = x[1].hypot(x[2]);
        if x[0] < flo || x[0] > fhi || e > cfg.emax {
            return f64::INFINITY;
        }
        -star.gain(1.0 / x[0], e, x[2].atan2(x[1]), mode, w).total(mode)
    };
    let step = [(0.1 / base).min(0.05 * x0[0]), 0.08, 0.08];
    let mut s: Vec<(f64, [f64; 3])> = vec![(f(&x0), x0)];
    for d in 0..3 {
        let mut x = x0;
        x[d] += step[d];
        let mut v = f(&x);
        if v.is_infinite() {
            x[d] = x0[d] - step[d];
            v = f(&x);
        }
        s.push((v, x));
    }
    for _ in 0..140 {
        s.sort_by(|a, b| a.0.total_cmp(&b.0));
        if (s[3].0 - s[0].0).abs() < 1e-4 {
            break;
        }
        let mut c = [0.0; 3];
        for v in &s[..3] {
            for d in 0..3 {
                c[d] += v.1[d] / 3.0;
            }
        }
        let worst = s[3];
        let at = |t: f64| -> [f64; 3] { std::array::from_fn(|d| c[d] + t * (worst.1[d] - c[d])) };
        let xr = at(-1.0);
        let fr = f(&xr);
        if fr < s[0].0 {
            let xe = at(-2.0);
            let fe = f(&xe);
            s[3] = if fe < fr { (fe, xe) } else { (fr, xr) };
        } else if fr < s[2].0 {
            s[3] = (fr, xr);
        } else {
            let xc = if fr < worst.0 { at(-0.5) } else { at(0.5) };
            let fc = f(&xc);
            if fc < worst.0.min(fr) {
                s[3] = (fc, xc);
            } else {
                let b = s[0].1;
                for v in s[1..].iter_mut() {
                    for d in 0..3 {
                        v.1[d] = b[d] + 0.5 * (v.1[d] - b[d]);
                    }
                    v.0 = f(&v.1);
                }
            }
        }
    }
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    (-s[0].0, s[0].1)
}
