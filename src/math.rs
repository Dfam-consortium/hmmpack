//! Pinned floating-point math.
//!
//! The decoder recomputes some model values with `exp`, `log` and log-gamma. The system
//! math library does not promise the same last bit on every platform, so these three
//! functions are implemented here using only IEEE 754 addition, subtraction,
//! multiplication and division, which are exactly specified. Every build therefore
//! computes bit-identical results. Never call `f64::exp`, `f64::ln` or `mul_add` in the
//! codec, and never change these functions for an existing format version.
//!
//! `exp` and `log` follow the classic fdlibm algorithms (as used by musl and FreeBSD).
//! fdlibm carries this notice, which is preserved here for those two functions:
//!
//! > Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//! > Developed at SunPro, a Sun Microsystems, Inc. business.
//! > Permission to use, copy, modify, and distribute this
//! > software is freely granted, provided that this notice
//! > is preserved.

// The constants are fdlibm's, digit for digit; do not let a lint "simplify" them.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const INV_LN2: f64 = 1.44269504088896338700e+00;

const P1: f64 = 1.66666666666666019037e-01;
const P2: f64 = -2.77777777770155933842e-03;
const P3: f64 = 6.61375632143793436117e-05;
const P4: f64 = -1.65339022054652515390e-06;
const P5: f64 = 4.13813679705723846039e-08;

const LG1: f64 = 6.666666666666735130e-01;
const LG2: f64 = 3.999999999940941908e-01;
const LG3: f64 = 2.857142874366239149e-01;
const LG4: f64 = 2.222219843214978396e-01;
const LG5: f64 = 1.818357216161805012e-01;
const LG6: f64 = 1.531383769920937332e-01;
const LG7: f64 = 1.479819860511658591e-01;

#[inline]
fn pow2(n: i32) -> f64 {
    f64::from_bits(((0x3ff + n) as u64) << 52)
}

fn scalbn(mut y: f64, mut n: i32) -> f64 {
    if n > 1023 {
        y *= pow2(1023);
        n -= 1023;
        if n > 1023 {
            y *= pow2(1023);
            n -= 1023;
            if n > 1023 {
                n = 1023;
            }
        }
    } else if n < -1022 {
        y *= pow2(-969);
        n += 969;
        if n < -1022 {
            y *= pow2(-969);
            n += 969;
            if n < -1022 {
                n = -1022;
            }
        }
    }
    y * pow2(n)
}

/// e^x.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.782712893383973096 {
        return f64::INFINITY;
    }
    if x < -745.13321910194110842 {
        return 0.0;
    }
    let (hi, lo, k);
    if x.abs() > 0.34657359027997264 {
        let kk = (INV_LN2 * x + if x < 0.0 { -0.5 } else { 0.5 }) as i32;
        let t = kk as f64;
        hi = x - t * LN2_HI;
        lo = t * LN2_LO;
        k = kk;
    } else {
        hi = x;
        lo = 0.0;
        k = 0;
    }
    let r = hi - lo;
    let t = r * r;
    let c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    let y = 1.0 + (r * c / (2.0 - c) - lo + hi);
    if k == 0 { y } else { scalbn(y, k) }
}

/// Natural logarithm.
pub fn log(x: f64) -> f64 {
    let mut ix = x.to_bits();
    let mut hx = (ix >> 32) as u32;
    let mut k: i32 = 0;
    if hx < 0x0010_0000 || (hx >> 31) != 0 {
        if ix << 1 == 0 {
            return f64::NEG_INFINITY;
        }
        if (hx >> 31) != 0 {
            return f64::NAN;
        }
        k -= 54;
        ix = (x * pow2(54)).to_bits();
        hx = (ix >> 32) as u32;
    } else if hx >= 0x7ff0_0000 {
        return x;
    } else if hx == 0x3ff0_0000 && (ix << 32) == 0 {
        return 0.0;
    }
    hx = hx.wrapping_add(0x3ff0_0000 - 0x3fe6_a09e);
    k += (hx >> 20) as i32 - 0x3ff;
    hx = (hx & 0x000f_ffff) + 0x3fe6_a09e;
    ix = ((hx as u64) << 32) | (ix & 0xffff_ffff);
    let m = f64::from_bits(ix);
    let f = m - 1.0;
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (LG2 + w * (LG4 + w * LG6));
    let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    let r = t2 + t1;
    let dk = k as f64;
    s * (hfsq + r) + dk * LN2_LO - hfsq + f + dk * LN2_HI
}

/// ln Gamma(x) for x > 0: shift the argument up by 8, then a Stirling series.
pub fn gammaln(x: f64) -> f64 {
    let prod = x * (x + 1.0) * (x + 2.0) * (x + 3.0) * (x + 4.0) * (x + 5.0) * (x + 6.0) * (x + 7.0);
    let y = x + 8.0;
    let y2 = 1.0 / (y * y);
    let ser = (1.0 / 12.0 - y2 * (1.0 / 360.0 - y2 * (1.0 / 1260.0 - y2 * (1.0 / 1680.0 - y2 / 1188.0)))) / y;
    (y - 0.5) * log(y) - y + 0.9189385332046727 + ser - log(prod)
}

/// Round to nearest integer, ties to even (exact in IEEE 754).
#[inline]
pub fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 4e-16 * b.abs().max(f64::MIN_POSITIVE)
    }

    #[test]
    fn exp_and_log_are_accurate() {
        let mut x = -700.0;
        while x < 700.0 {
            assert!(close(exp(x), x.exp()), "exp({x})");
            x += 0.37123;
        }
        let mut v = 1e-300;
        while v < 1e300 {
            assert!(close(log(v), v.ln()) || (log(v) - v.ln()).abs() < 3e-16, "log({v})");
            v *= 1.0731;
        }
        for i in 1..20000 {
            let v = i as f64 / 10000.0;
            assert!((log(v) - v.ln()).abs() <= 3e-16 * v.ln().abs().max(1.0), "log({v})");
            assert!(close(exp(-v * 80.0), (-v * 80.0).exp()));
        }
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(log(1.0), 0.0);
        assert_eq!(exp(-1e9), 0.0);
    }

    #[test]
    fn gammaln_matches_known_values() {
        // ln Gamma(n) = ln (n-1)!
        assert!(gammaln(1.0).abs() < 1e-12);
        assert!(gammaln(2.0).abs() < 1e-12);
        assert!((gammaln(5.0) - 24f64.ln()).abs() < 1e-12);
        assert!((gammaln(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
        assert!((gammaln(11.0) - 3628800f64.ln()).abs() < 1e-11);
    }

    /// Bit-level fingerprint of the three functions. If this changes, blobs written by
    /// earlier builds may stop decoding: do not update the constant, find the cause.
    #[test]
    fn math_is_pinned() {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |v: f64| {
            h ^= v.to_bits();
            h = h.wrapping_mul(0x100000001b3);
        };
        for i in 0..40000 {
            let t = i as f64;
            mix(exp(-t / 237.0));
            mix(exp(t / 3111.0 - 6.0));
            mix(log(1e-9 + t * 0.013));
            mix(gammaln(0.03 + t * 0.0171));
        }
        assert_eq!(h, PINNED, "fingerprint {h:#018x}");
    }
    const PINNED: u64 = 0xa34644da3c8922e1;
}
