//! Python bindings. Stars are passed as flat arrays plus offsets (CSR layout).
pub mod linalg;
pub mod orbit;
pub mod search;

use numpy::{ndarray::Array2, IntoPyArray, PyArray2, PyReadonlyArray1};
use orbit::{Mode, Scratch, Star};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use search::{frequency_grid, search, Config};

type A<'py> = PyReadonlyArray1<'py, f64>;
const NPAR: usize = 13;
const NCOL: usize = 2 + 3 * NPAR;

fn check(off: &[i64], n: usize, name: &str) -> PyResult<()> {
    if off.is_empty() || off[0] != 0 || *off.last().unwrap() as usize != n || off.windows(2).any(|w| w[1] < w[0]) {
        return Err(PyValueError::new_err(format!("bad offsets for {name}")));
    }
    Ok(())
}

/// Search every star. Returns (n_star, 41): chi2_ast0, chi2_rv0, then for each of
/// astrometry-only, RV-only and joint: P, e, phi, gain_ast, gain_rv,
/// score_ast, score_rv, A, B, F, G, C, H.
#[pyfunction]
#[pyo3(signature = (aoff, ta, eta, sa, psi, plx, voff, tv, rv, sv, pmin=5.0, pmax=4000.0, oversample=4.0, n_peaks=10, emax=0.95, threads=0))]
#[allow(clippy::too_many_arguments)]
fn search_many<'py>(
    py: Python<'py>, aoff: PyReadonlyArray1<i64>, ta: A, eta: A, sa: A, psi: A, plx: A,
    voff: PyReadonlyArray1<i64>, tv: A, rv: A, sv: A,
    pmin: f64, pmax: f64, oversample: f64, n_peaks: usize, emax: f64, threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (ao, vo) = (aoff.as_slice()?, voff.as_slice()?);
    let (ta, eta, sa, psi, plx) = (ta.as_slice()?, eta.as_slice()?, sa.as_slice()?, psi.as_slice()?, plx.as_slice()?);
    let (tv, rv, sv) = (tv.as_slice()?, rv.as_slice()?, sv.as_slice()?);
    check(ao, ta.len(), "astrometry")?;
    check(vo, tv.len(), "rv")?;
    if ao.len() != vo.len() || [eta.len(), sa.len(), psi.len(), plx.len()].iter().any(|&l| l != ta.len())
        || rv.len() != tv.len() || sv.len() != tv.len() {
        return Err(PyValueError::new_err("array lengths disagree"));
    }
    if !(pmin > 0.0 && pmax > pmin && oversample > 0.0 && (0.0..1.0).contains(&emax)) {
        return Err(PyValueError::new_err("need 0 < pmin < pmax, oversample > 0, 0 <= emax < 1"));
    }
    let cfg = Config { pmin, pmax, oversample, n_peaks, emax };
    let n = ao.len() - 1;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let rows: Vec<[f64; NCOL]> = py.detach(|| pool.install(|| {
        (0..n).into_par_iter().with_max_len(16).map(|i| {
            let (a, b) = (ao[i] as usize, ao[i + 1] as usize);
            let (c, d) = (vo[i] as usize, vo[i + 1] as usize);
            let s = Star::new(&ta[a..b], &eta[a..b], &sa[a..b], &psi[a..b], &plx[a..b], &tv[c..d], &rv[c..d], &sv[c..d]);
            let mut o = [f64::NAN; NCOL];
            o[0] = s.chi2_ast0;
            o[1] = s.chi2_rv0;
            if b - a > 0 || d - c > 0 {
                for (k, r) in search(&s, &cfg).iter().enumerate() {
                    let q = 2 + NPAR * k;
                    o[q..q + 7].copy_from_slice(&[r.period, r.e, r.phi, r.gain.ast, r.gain.rv, r.gain.score_ast, r.gain.score_rv]);
                    o[q + 7..q + NPAR].copy_from_slice(&r.gain.lin);
                }
            }
            o
        }).collect()
    }));
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    Ok(Array2::from_shape_vec((n, NCOL), flat).unwrap().into_pyarray(py))
}

/// Circular-orbit periodogram of one star: rows (period, score_ast, score_rv).
#[pyfunction]
#[pyo3(signature = (ta, eta, sa, psi, plx, tv, rv, sv, pmin=5.0, pmax=4000.0, oversample=8.0))]
#[allow(clippy::too_many_arguments)]
fn periodogram<'py>(
    py: Python<'py>, ta: A, eta: A, sa: A, psi: A, plx: A, tv: A, rv: A, sv: A,
    pmin: f64, pmax: f64, oversample: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = Star::new(ta.as_slice()?, eta.as_slice()?, sa.as_slice()?, psi.as_slice()?, plx.as_slice()?,
                      tv.as_slice()?, rv.as_slice()?, sv.as_slice()?);
    let cfg = Config { pmin, pmax, oversample, n_peaks: 1, emax: 0.0 };
    let mut w = Scratch::new();
    let fr = frequency_grid(&cfg, s.baseline());
    let v: Vec<f64> = fr.iter().flat_map(|f| {
        let g = s.gain(1.0 / f, 0.0, 0.0, Mode::Joint, &mut w);
        [1.0 / f, g.score_ast, g.score_rv]
    }).collect();
    Ok(Array2::from_shape_vec((fr.len(), 3), v).unwrap().into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(search_many, m)?)?;
    m.add_function(wrap_pyfunction!(periodogram, m)?)?;
    Ok(())
}
