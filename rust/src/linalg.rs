//! Tiny dense helpers. Everything is stack- or Vec-based; the systems are at most 4x4.

/// Solve the symmetric positive-definite system `m x = b` of size `n <= 4`.
/// Returns `(x, b.x)`; `b.x` is the chi-square reduction. A rank-deficient
/// direction is dropped (its coefficient is set to zero) rather than amplified.
#[inline]
pub fn solve_spd<const N: usize>(m: &[[f64; N]; N], b: &[f64; N]) -> ([f64; N], f64) {
    let mut l = [[0.0; N]; N];
    let mut ok = [true; N];
    let mut y = [0.0; N];
    let mut gain = 0.0;
    for i in 0..N {
        for j in 0..i {
            if !ok[j] {
                continue;
            }
            let mut s = m[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            l[i][j] = s / l[j][j];
        }
        let mut d = m[i][i];
        for k in 0..i {
            d -= l[i][k] * l[i][k];
        }
        if d <= 1e-9 * m[i][i] || !(d > 0.0) {
            ok[i] = false;
            for k in 0..i {
                l[i][k] = 0.0;
            }
            continue;
        }
        l[i][i] = d.sqrt();
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
        gain += y[i] * y[i];
    }
    let mut x = [0.0; N];
    for i in (0..N).rev() {
        if !ok[i] {
            continue;
        }
        let mut s = y[i];
        for k in i + 1..N {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    (x, gain)
}

/// Orthonormal basis (modified Gram-Schmidt, applied twice) of the given columns.
pub fn orthonormalise(cols: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for mut c in cols {
        let n0 = dot(&c, &c).sqrt();
        for _ in 0..2 {
            project_out(&q, &mut c);
        }
        let n = dot(&c, &c).sqrt();
        if n > 1e-10 * n0 && n > 0.0 {
            c.iter_mut().for_each(|v| *v /= n);
            q.push(c);
        }
    }
    q
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Four independent lanes let the compiler vectorise the reduction.
    let mut l = [0.0; 4];
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let tail: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..4 {
            l[k] += x[k] * y[k];
        }
    }
    l[0] + l[1] + l[2] + l[3] + tail
}

#[inline]
pub fn project_out(q: &[Vec<f64>], v: &mut [f64]) {
    for c in q {
        let p = dot(c, v);
        for (x, y) in v.iter_mut().zip(c) {
            *x -= p * y;
        }
    }
}
