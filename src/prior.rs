//! HMMER3 nucleic match-emission mixture Dirichlet prior (identical in 3.1b2 .. 3.4).
//!
//! These constants are part of the blob format: the decoder uses them to rebuild
//! one- and two-letter columns. They must never change for an existing format version.

use std::sync::OnceLock;

use crate::math::{exp, gammaln, log};

const MIX: [f64; 4] = [0.24, 0.26, 0.08, 0.42];
const ALPHA: [[f64; 4]; 4] = [
    [0.16, 0.45, 0.12, 0.39],
    [0.09, 0.03, 0.09, 0.04],
    [1.29, 0.40, 6.58, 0.51],
    [1.74, 1.49, 1.57, 1.95],
];

struct Tables {
    sum_alpha: [f64; 4],
    log_beta: [f64; 4],
    log_mix: [f64; 4],
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Tables { sum_alpha: [0.0; 4], log_beta: [0.0; 4], log_mix: [0.0; 4] };
        for q in 0..4 {
            let mut s = 0.0;
            let mut g = 0.0;
            for a in 0..4 {
                s += ALPHA[q][a];
                g += gammaln(ALPHA[q][a]);
            }
            t.sum_alpha[q] = s;
            t.log_beta[q] = g - gammaln(s);
            t.log_mix[q] = log(MIX[q]);
        }
        t
    })
}

/// Posterior mean emission probabilities for weighted counts `c`.
pub fn post_mean(c: &[f64; 4]) -> [f64; 4] {
    let t = tables();
    let w_total = c[0] + c[1] + c[2] + c[3];
    let mut ca = [[0.0f64; 4]; 4];
    let mut lg = [0.0f64; 4];
    for q in 0..4 {
        let mut g = 0.0;
        for a in 0..4 {
            ca[q][a] = c[a] + ALPHA[q][a];
            g += gammaln(ca[q][a]);
        }
        lg[q] = g - gammaln(w_total + t.sum_alpha[q]) - t.log_beta[q] + t.log_mix[q];
    }
    let mut mx = lg[0];
    for q in 1..4 {
        if lg[q] > mx {
            mx = lg[q];
        }
    }
    let mut w = [0.0f64; 4];
    let mut ws = 0.0;
    for q in 0..4 {
        w[q] = exp(lg[q] - mx);
        ws += w[q];
    }
    let mut out = [0.0f64; 4];
    for q in 0..4 {
        let wq = w[q] / ws;
        let denom = w_total + t.sum_alpha[q];
        for a in 0..4 {
            out[a] += wq * ca[q][a] / denom;
        }
    }
    out
}
