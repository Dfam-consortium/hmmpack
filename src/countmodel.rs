//! Count-space model of HMMER3 DNA match emissions.
//!
//! A column whose seed alignment shows only one (class 1) or two (class 2) distinct
//! letters is fully determined by hmmbuild's mixture Dirichlet prior plus one or two
//! numbers: the column weight W and the fraction f of the second letter. They are stored
//! as integers `w = ln(W) * 2^17` and `g = logit(f) * 2^17`, plus a residual of -1..1 per
//! letter.

use crate::math::{exp, log, rint};
use crate::prior::post_mean;

pub const Q: f64 = 131072.0;
pub const WMIN: i64 = -12 * 131072;
/// Encoder-side limit; above e^11 log-gamma loses too much precision to trust.
pub const WMAX: i64 = 11 * 131072;
pub const GLIM: i64 = 30 * 131072;
/// A recomputed value is only used if it is at least this far (in 1e-5 units) from x.5.
pub const GUARD: f64 = 1e-3;

/// True if rounding `x` cannot be changed by a small floating-point difference.
#[inline]
pub fn safe(x: f64) -> bool {
    (x - x.floor() - 0.5).abs() > GUARD
}

/// Unrounded scaled -ln(p) row for major letter `a`, weight code `w` and optionally a
/// second letter with fraction code `g`.
pub fn rows_raw(a: usize, w: f64, second: Option<(usize, f64)>) -> [f64; 4] {
    let weight = exp(w / Q);
    let mut c = [0.0f64; 4];
    match second {
        None => c[a] = weight,
        Some((b, g)) => {
            let f = 1.0 / (1.0 + exp(-g / Q));
            c[a] = weight * (1.0 - f);
            c[b] = weight * f;
        }
    }
    let p = post_mean(&c);
    [-log(p[0]) * 1e5, -log(p[1]) * 1e5, -log(p[2]) * 1e5, -log(p[3]) * 1e5]
}

pub fn rows(a: usize, w: f64, second: Option<(usize, f64)>) -> [i64; 4] {
    let x = rows_raw(a, w, second);
    [rint(x[0]) as i64, rint(x[1]) as i64, rint(x[2]) as i64, rint(x[3]) as i64]
}

/// m->i / m->d value expected when no insert or delete was observed: -ln(0.1/(W+2.2)).
pub fn u_raw(w: i64) -> f64 {
    -log(0.1 / (exp(w as f64 / Q) + 2.2)) * 1e5
}

pub fn u_from_w(w: i64) -> i64 {
    rint(u_raw(w)) as i64
}

/// Does the model reproduce `obs` within +-1 with every value safely rounded?
fn fit(a: usize, w: f64, obs: &[i64], second: Option<(usize, f64)>) -> (bool, [i64; 4]) {
    let x = rows_raw(a, w, second);
    let mut p = [0i64; 4];
    let mut ok = true;
    for j in 0..4 {
        p[j] = rint(x[j]) as i64;
        if (p[j] - obs[j]).abs() > 1 || !safe(x[j]) {
            ok = false;
        }
    }
    (ok, p)
}

/// For a fixed weight code, find the fraction code that reproduces `obs`.
fn solve_g(obs: &[i64], a: usize, b: usize, w: i64) -> Option<i64> {
    let (mut lo, mut hi) = (-30.0f64, 30.0f64);
    for _ in 0..48 {
        let mid = (lo + hi) / 2.0;
        if rows(a, w as f64, Some((b, mid * Q)))[b] > obs[b] {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let g0 = rint((lo + hi) / 2.0 * Q) as i64;
    for d in [0i64, -1, 1, -2, 2] {
        let gd = (g0 + d).clamp(-GLIM, GLIM);
        if fit(a, w as f64, obs, Some((b, gd as f64))).0 {
            return Some(gd);
        }
    }
    None
}

/// Free two-parameter fit (ln W, logit f) by damped Newton iteration; returns the weight code.
fn newton_w(obs: &[i64], a: usize, b: usize, z: usize) -> i64 {
    let tgt = [obs[b] as f64 / 1e5, obs[z] as f64 / 1e5];
    let eval = |x: [f64; 2]| -> [f64; 2] {
        let weight = exp(x[0]);
        let f = 1.0 / (1.0 + exp(-x[1]));
        let mut c = [0.0f64; 4];
        c[a] = weight * (1.0 - f);
        c[b] = weight * f;
        let p = post_mean(&c);
        [-log(p[b]) - tgt[0], -log(p[z]) - tgt[1]]
    };
    let mut x = [1.0f64, -1.0f64];
    let h = 1e-6;
    for _ in 0..40 {
        let f0 = eval(x);
        let fa = eval([x[0] + h, x[1]]);
        let fb = eval([x[0], x[1] + h]);
        let j = [[(fa[0] - f0[0]) / h, (fb[0] - f0[0]) / h], [(fa[1] - f0[1]) / h, (fb[1] - f0[1]) / h]];
        let mut det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if det.abs() < 1e-12 {
            det = 1e-12;
        }
        let dx0 = (j[1][1] * f0[0] - j[0][1] * f0[1]) / det;
        let dx1 = (-j[1][0] * f0[0] + j[0][0] * f0[1]) / det;
        x = [(x[0] - dx0.clamp(-2.0, 2.0)).clamp(-12.0, 14.0), (x[1] - dx1.clamp(-2.0, 2.0)).clamp(-30.0, 30.0)];
        if x[0].is_nan() || x[1].is_nan() {
            return 0;
        }
    }
    rint(x[0] * Q) as i64
}

/// Per-column classification of a DNA match-emission matrix.
pub struct Classes {
    /// 0 general, 1 one-letter, 2 two-letter.
    pub cls: Vec<u8>,
    /// Most probable letter (first minimum of the row).
    pub a: Vec<u8>,
    /// Second letter (class 2 only).
    pub b: Vec<u8>,
    pub w: Vec<i64>,
    pub g: Vec<i64>,
    /// Residual code 0..80 (classes 1 and 2).
    pub res: Vec<u8>,
}

/// Indices of a row sorted by value, ties in index order.
fn order(row: &[i64]) -> [usize; 4] {
    let mut o = [0usize, 1, 2, 3];
    o.sort_by_key(|&i| (row[i], i));
    o
}

pub fn classify(mat: &[i64]) -> Classes {
    let n = mat.len() / 4;
    let mut out = Classes { cls: vec![0; n], a: vec![0; n], b: vec![0; n], w: vec![0; n], g: vec![0; n], res: vec![40; n] };
    let mut prev: Option<i64> = None; // weight chosen for the latest class-1 column (unclipped)
    let mut last1: Option<i64> = None; // same, clipped: candidate weight for class-2 columns
    for i in 0..n {
        let obs = &mat[i * 4..i * 4 + 4];
        let o = order(obs);
        let (a, b, z) = (o[0], o[1], o[3]);
        out.a[i] = a as u8;
        out.b[i] = b as u8;
        // ---- class 1: bisection on ln W so that the rarest letter matches
        let (mut lo, mut hi) = (-12.0f64, 14.0f64);
        for _ in 0..48 {
            let mid = (lo + hi) / 2.0;
            if rows(a, mid * Q, None)[z] < obs[z] {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let w0 = rint((lo + hi) / 2.0 * Q) as i64;
        let mut okd = [false; 7];
        let mut best: Option<(i64, usize)> = None;
        for (j, d) in (-3i64..=3).enumerate() {
            let (ok, p) = fit(a, (w0 + d).clamp(WMIN, WMAX) as f64, obs, None);
            okd[j] = ok;
            if ok {
                let cost = (0..4).map(|k| (p[k] - obs[k]).abs()).sum::<i64>() * 8 + d.abs();
                if best.is_none_or(|(c, _)| cost < c) {
                    best = Some((cost, j));
                }
            }
        }
        if let Some((_, jbest)) = best {
            // keep the previous weight whenever it still fits, so the weight stream repeats
            let keep = prev.filter(|&p| {
                let j = p - w0 + 3;
                (0..7).contains(&j) && okd[j as usize]
            });
            let w = keep.unwrap_or(w0 + jbest as i64 - 3);
            prev = Some(w);
            let wc = w.clamp(WMIN, WMAX);
            last1 = Some(wc);
            out.cls[i] = 1;
            out.w[i] = wc;
            let p = rows(a, wc as f64, None);
            if let Some(r) = residual(obs, &p) {
                out.res[i] = r;
            } else {
                out.cls[i] = 0;
            }
            continue;
        }
        // ---- class 2: first the weight of the last class-1 column, then a free fit
        let mut found: Option<(i64, i64)> = None;
        if let Some(cand) = last1 {
            if let Some(g) = solve_g(obs, a, b, cand) {
                found = Some((cand, g));
            }
        }
        if found.is_none() {
            let wf = newton_w(obs, a, b, z);
            for d in [0i64, -1, 1, -2, 2] {
                let wd = (wf + d).clamp(WMIN, WMAX);
                if let Some(g) = solve_g(obs, a, b, wd) {
                    found = Some((wd, g));
                    break;
                }
            }
        }
        if let Some((w, g)) = found {
            let p = rows(a, w as f64, Some((b, g as f64)));
            if let Some(r) = residual(obs, &p) {
                out.cls[i] = 2;
                out.w[i] = w;
                out.g[i] = g;
                out.res[i] = r;
            }
        }
    }
    out
}

fn residual(obs: &[i64], p: &[i64; 4]) -> Option<u8> {
    let mut r = 0i64;
    for j in 0..4 {
        let d = obs[j] - p[j] + 1;
        if !(0..=2).contains(&d) {
            return None;
        }
        r = r * 3 + d;
    }
    Some(r as u8)
}

/// Rebuild one class-1 or class-2 column.
pub fn rebuild(cls: u8, a: usize, b: usize, w: i64, g: i64, res: u8) -> [i64; 4] {
    let mut p = if cls == 1 { rows(a, w as f64, None) } else { rows(a, w as f64, Some((b, g as f64))) };
    let r = res as i64;
    let d = [r / 27, r / 9 % 3, r / 3 % 3, r % 3];
    for j in 0..4 {
        p[j] += d[j] - 1;
    }
    p
}
