//! The blob format: encoder and decoder.
//!
//! Blob byte 0 is the representation: 0 = plain .xz of the model text, [`VERSION`] = the
//! structured format below. Numbers are -ln(p) values held as integers scaled by 1e5.
//!
//! Anything the decoder recomputes in floating point (sum-to-one predictions, prior-model
//! columns, transition predictions) is only relied on when its unrounded value is at
//! least [`countmodel::GUARD`] from a rounding boundary; otherwise the encoder stores the
//! value explicitly. A CRC-32 of the complete decoded text (header, annotation and numbers)
//! is checked at the end.

use std::collections::BTreeMap;

use std::io::Write as _;
use crate::container::{MAX_TEXT, Reader, Writer, crc32, put_uv, xz_decode, xz_encode};
use crate::countmodel as cm;
use crate::hmmio::{self, Model, tokens};
use crate::math::{exp, log, rint};
use crate::{Error, Result};

/// Structured format version (first byte of a structured blob).
pub const VERSION: u8 = 2;
const INS_DEF: i64 = 138629; // ln 4
const TI_DEF: [i64; 2] = [146634, 26236];
const TD_DEF: [i64; 2] = [109861, 40547];
const ESC: u8 = 255;
/// Most match states x alphabet size in a structured blob. Any model text within
/// [`MAX_TEXT`] is smaller (each value takes at least 9 bytes, twice per state).
const MAX_VALUES: usize = 1 << 22;

/// Whether a model's dimensions are within what the structured format accepts.
fn dims_ok(k: usize, nm: usize) -> bool {
    (2..=255).contains(&k) && nm > 0 && nm.checked_mul(k).is_some_and(|v| v <= MAX_VALUES)
}
const DNA: [&[u8]; 4] = [b"A", b"C", b"G", b"T"];

fn corrupt<T>(msg: &'static str) -> Result<T> {
    Err(Error::Corrupt(msg))
}

fn model_err<T>(msg: &str) -> Result<T> {
    Err(Error::Model(msg.to_string()))
}

// ------------------------------------------------------------------ small helpers

fn zz(a: i64) -> i64 {
    if a >= 0 { 2 * a } else { -2 * a - 1 }
}

fn uzz(a: i64) -> i64 {
    if a & 1 != 0 { -((a + 1) / 2) } else { a / 2 }
}

fn argmin(row: &[i64]) -> usize {
    let mut m = 0;
    for j in 1..row.len() {
        if row[j] < row[m] {
            m = j;
        }
    }
    m
}

fn packbits(bits: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            out[i / 8] |= 0x80 >> (i % 8);
        }
    }
    out
}

fn unpackbits(bytes: &[u8], n: usize) -> Result<Vec<bool>> {
    if bytes.len() != n.div_ceil(8) {
        return corrupt("flag stream has the wrong length");
    }
    Ok((0..n).map(|i| bytes[i / 8] & (0x80 >> (i % 8)) != 0).collect())
}

fn expect_len<T>(v: &[T], n: usize) -> Result<()> {
    if v.len() == n { Ok(()) } else { corrupt("stream has the wrong length") }
}

// ------------------------------------------------------------------ sum-to-one prediction

/// Given all but one -ln(p) value of a distribution, predict the last (unrounded).
fn predict_raw(others: &[i64]) -> f64 {
    let mut s = 0.0;
    for &v in others {
        s += exp(-(v as f64) / 1e5);
    }
    let mut rest = 1.0 - s;
    if rest.is_nan() || rest <= 1e-300 {
        rest = 1e-300;
    }
    -log(rest) * 1e5
}

/// Store each target as a residual against its prediction, or explicitly when the
/// prediction is near a rounding boundary or the residual is large.
fn enc_pred(w: &mut Writer, name: &'static str, target: &[i64], others: &[i64], m: usize) -> Result<()> {
    let mut code = Vec::with_capacity(target.len());
    let mut esc = Vec::new();
    for (i, &t) in target.iter().enumerate() {
        let x = predict_raw(&others[i * m..(i + 1) * m]);
        let res = t - rint(x) as i64;
        if !cm::safe(x) || res.abs() > 100 {
            code.push(ESC);
            esc.push(t);
        } else {
            code.push((res + 128) as u8);
        }
    }
    w.put(name, &code)?;
    w.ints(name, &esc, 3)
}

struct Pred {
    code: Vec<u8>,
    esc: Vec<i64>,
}

impl Pred {
    fn read(r: &mut Reader) -> Result<Pred> {
        Ok(Pred { code: r.get()?, esc: r.ints(3)? })
    }

    fn apply(&self, others: &[i64], m: usize) -> Result<Vec<i64>> {
        expect_len(others, self.code.len() * m)?;
        let mut e = self.esc.iter();
        let mut out = Vec::with_capacity(self.code.len());
        for (i, &c) in self.code.iter().enumerate() {
            if c == ESC {
                out.push(*e.next().ok_or(Error::Corrupt("missing explicit value"))?);
            } else {
                out.push(rint(predict_raw(&others[i * m..(i + 1) * m])) as i64 + c as i64 - 128);
            }
        }
        if e.next().is_some() {
            return corrupt("unused explicit value");
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------ generic simplex groups

/// Rows of k values with sum(exp(-v)) == 1: store the position of the smallest, the other
/// k-1 values, and the smallest as a prediction residual.
fn enc_group(w: &mut Writer, name: &'static str, v: &[i64], k: usize) -> Result<()> {
    let n = v.len() / k;
    if v.iter().any(|&x| x < 0) {
        return model_err("'*' or negative value in a probability row");
    }
    let mut am = Vec::with_capacity(n);
    let mut others = Vec::with_capacity(n * (k - 1));
    let mut target = Vec::with_capacity(n);
    for row in v.chunks_exact(k) {
        let a = argmin(row);
        am.push(a as u8);
        target.push(row[a]);
        others.extend(row.iter().enumerate().filter(|&(j, _)| j != a).map(|(_, &x)| x));
    }
    w.put(name, &am)?;
    enc_pred(w, name, &target, &others, k - 1)?;
    for j in 0..k - 1 {
        let col: Vec<i64> = (0..n).map(|i| others[i * (k - 1) + j]).collect();
        w.ints(name, &col, 3)?;
    }
    Ok(())
}

/// Decode `n` rows of `k` values; every stream length is checked before allocating.
fn dec_group(r: &mut Reader, n: usize, k: usize) -> Result<Vec<i64>> {
    let am = r.get()?;
    expect_len(&am, n)?;
    let pred = Pred::read(r)?;
    expect_len(&pred.code, n)?;
    let mut others = vec![0i64; n * (k - 1)];
    for j in 0..k - 1 {
        let col = r.ints(3)?;
        expect_len(&col, n)?;
        for i in 0..n {
            others[i * (k - 1) + j] = col[i];
        }
    }
    let last = pred.apply(&others, k - 1)?;
    let mut v = Vec::with_capacity(n * k);
    for i in 0..n {
        let a = am[i] as usize;
        if a >= k {
            return corrupt("bad argmin");
        }
        let o = &others[i * (k - 1)..(i + 1) * (k - 1)];
        v.extend_from_slice(&o[..a]);
        v.push(last[i]);
        v.extend_from_slice(&o[a..]);
    }
    Ok(v)
}

/// Rows equal to `default` cost one flag bit; the rest go through [`enc_group`].
fn enc_flagged(w: &mut Writer, name: &'static str, v: &[i64], k: usize, default: &[i64]) -> Result<()> {
    let isdef: Vec<bool> = v.chunks_exact(k).map(|row| row == default).collect();
    w.put(name, &packbits(&isdef))?;
    let rest: Vec<i64> = v.chunks_exact(k).zip(&isdef).filter(|&(_, &d)| !d).flat_map(|(row, _)| row.iter().copied()).collect();
    enc_group(w, name, &rest, k)
}

fn dec_flagged(r: &mut Reader, n: usize, k: usize, default: &[i64]) -> Result<Vec<i64>> {
    let isdef = unpackbits(&r.get()?, n)?;
    let rest = dec_group(r, isdef.iter().filter(|&&d| !d).count(), k)?;
    let mut it = rest.chunks_exact(k);
    let mut v = Vec::with_capacity(n * k);
    for &d in &isdef {
        v.extend_from_slice(if d { default } else { it.next().unwrap() });
    }
    Ok(v)
}

// ------------------------------------------------------------------ DNA match emissions

/// Weight code of the latest column with a known weight, per column.
fn running(cls: &[u8], w: &[i64]) -> Vec<Option<i64>> {
    let mut last = None;
    cls.iter()
        .zip(w)
        .map(|(&c, &wc)| {
            if c > 0 {
                last = Some(wc);
            }
            last
        })
        .collect()
}

fn enc_mat_dna(w: &mut Writer, mat: &[i64]) -> Result<Vec<Option<i64>>> {
    const N: &str = "mat";
    if mat.iter().any(|&x| x < 0) {
        return model_err("'*' in match emissions");
    }
    let c = cm::classify(mat);
    let n = c.cls.len();
    w.put(N, &c.cls)?;
    w.put(N, &c.a)?;
    let b2: Vec<u8> = (0..n).filter(|&i| c.cls[i] == 2).map(|i| c.b[i]).collect();
    w.put(N, &b2)?;
    let mut prev = 0;
    let mut wd = Vec::new();
    for i in (0..n).filter(|&i| c.cls[i] > 0) {
        wd.push(zz(c.w[i] - prev));
        prev = c.w[i];
    }
    w.ints(N, &wd, 3)?;
    let g2: Vec<i64> = (0..n).filter(|&i| c.cls[i] == 2).map(|i| c.g[i] + cm::GLIM).collect();
    w.ints(N, &g2, 3)?;
    let res: Vec<u8> = (0..n).filter(|&i| c.cls[i] > 0).map(|i| c.res[i]).collect();
    w.put(N, &res)?;
    // general columns
    let mut target = Vec::new();
    let mut others = Vec::new();
    for i in (0..n).filter(|&i| c.cls[i] == 0) {
        let row = &mat[i * 4..i * 4 + 4];
        let a = c.a[i] as usize;
        target.push(row[a]);
        others.extend((0..4).filter(|&j| j != a).map(|j| row[j]));
    }
    enc_pred(w, N, &target, &others, 3)?;
    for j in 0..3 {
        let col: Vec<i64> = others.iter().skip(j).step_by(3).copied().collect();
        w.ints(N, &col, 3)?;
    }
    Ok(running(&c.cls, &c.w))
}

fn dec_mat_dna(r: &mut Reader, n: usize) -> Result<(Vec<i64>, Vec<Option<i64>>)> {
    let cls = r.get()?;
    expect_len(&cls, n)?;
    let a = r.get()?;
    expect_len(&a, n)?;
    if cls.iter().any(|&c| c > 2) || a.iter().any(|&x| x > 3) {
        return corrupt("bad column class");
    }
    let nkn = cls.iter().filter(|&&c| c > 0).count();
    let n2 = cls.iter().filter(|&&c| c == 2).count();
    let b2 = r.get()?;
    expect_len(&b2, n2)?;
    if b2.iter().any(|&x| x > 3) {
        return corrupt("bad second letter");
    }
    let wd = r.ints(3)?;
    expect_len(&wd, nkn)?;
    let g2 = r.ints(3)?;
    expect_len(&g2, n2)?;
    let res = r.get()?;
    expect_len(&res, nkn)?;
    let pred = Pred::read(r)?;
    let m = n - nkn;
    expect_len(&pred.code, m)?;
    let mut others = vec![0i64; m * 3];
    for j in 0..3 {
        let col = r.ints(3)?;
        expect_len(&col, m)?;
        for i in 0..m {
            others[i * 3 + j] = col[i];
        }
    }
    let last = pred.apply(&others, 3)?;
    let mut mat = Vec::with_capacity(n * 4);
    let mut wall = vec![0i64; n];
    let (mut ik, mut i2, mut ig, mut wc) = (0, 0, 0, 0i64);
    for i in 0..n {
        let ai = a[i] as usize;
        if cls[i] > 0 {
            wc += uzz(wd[ik]);
            wall[i] = wc;
            let (b, g) = if cls[i] == 2 {
                i2 += 1;
                (b2[i2 - 1] as usize, g2[i2 - 1] - cm::GLIM)
            } else {
                (0, 0)
            };
            mat.extend_from_slice(&cm::rebuild(cls[i], ai, b, wc, g, res[ik]));
            ik += 1;
        } else {
            let o = &others[ig * 3..ig * 3 + 3];
            mat.extend_from_slice(&o[..ai]);
            mat.push(last[ig]);
            mat.extend_from_slice(&o[ai..]);
            ig += 1;
        }
    }
    Ok((mat, running(&cls, &wall)))
}

// ------------------------------------------------------------------ DNA insert emissions

/// Insert emissions are (c_a + 1)/(C + 4): letters never seen in an insert all share the
/// row maximum, so ties with the maximum are coded as a bit mask.
fn enc_ins_dna(w: &mut Writer, ins: &[i64]) -> Result<()> {
    const N: &str = "ins";
    let isdef: Vec<bool> = ins.chunks_exact(4).map(|r| r.iter().all(|&v| v == INS_DEF)).collect();
    w.put(N, &packbits(&isdef))?;
    let (mut sym, mut mxs, mut expl, mut target, mut others) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (row, _) in ins.chunks_exact(4).zip(&isdef).filter(|&(_, &d)| !d) {
        if row.iter().any(|&v| v < 0) {
            return model_err("'*' in insert emissions");
        }
        let mx = *row.iter().max().unwrap();
        let am = argmin(row);
        let mut mask = 0u8;
        for j in 0..4 {
            if row[j] == mx {
                mask |= 1 << j;
            } else if j != am {
                expl.push(row[j]);
            }
            if j != am {
                others.push(row[j]);
            }
        }
        sym.push(mask * 4 + am as u8);
        mxs.push(zz(mx - INS_DEF));
        target.push(row[am]);
    }
    w.put(N, &sym)?;
    w.ints(N, &mxs, 3)?;
    w.ints(N, &expl, 3)?;
    enc_pred(w, N, &target, &others, 3)
}

fn dec_ins_dna(r: &mut Reader, m: usize) -> Result<Vec<i64>> {
    let isdef = unpackbits(&r.get()?, m)?;
    let sym = r.get()?;
    let n = sym.len();
    expect_len(&sym, isdef.iter().filter(|&&d| !d).count())?;
    let mxs = r.ints(3)?;
    expect_len(&mxs, n)?;
    let expl = r.ints(3)?;
    let mut e = expl.iter();
    let mut x = vec![0i64; n * 4];
    let mut others = Vec::with_capacity(n * 3);
    for i in 0..n {
        let am = (sym[i] & 3) as usize;
        let mx = uzz(mxs[i]) + INS_DEF;
        for j in 0..4 {
            if (sym[i] >> 2) >> j & 1 == 1 {
                x[i * 4 + j] = mx;
            } else if j != am {
                x[i * 4 + j] = *e.next().ok_or(Error::Corrupt("missing insert value"))?;
            }
            if j != am {
                others.push(x[i * 4 + j]);
            }
        }
    }
    if e.next().is_some() {
        return corrupt("unused insert value");
    }
    let pred = Pred::read(r)?;
    expect_len(&pred.code, n)?;
    let last = pred.apply(&others, 3)?;
    let mut out = Vec::with_capacity(m * 4);
    let mut i = 0;
    for &d in &isdef {
        if d {
            out.extend_from_slice(&[INS_DEF; 4]);
        } else {
            x[i * 4 + (sym[i] & 3) as usize] = last[i];
            out.extend_from_slice(&x[i * 4..i * 4 + 4]);
            i += 1;
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ match transitions

/// m->m, m->i, m->d. The two that are not the smallest are often equal to the value the
/// column weight predicts for "no indel observed", or to each other.
fn enc_tm(w: &mut Writer, t3: &[i64], run: Option<&[Option<i64>]>) -> Result<()> {
    const N: &str = "tm";
    if t3.iter().any(|&v| v < 0) {
        return model_err("'*' in match transitions");
    }
    let (mut sym, mut o1, mut o2, mut target, mut others) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, row) in t3.chunks_exact(3).enumerate() {
        let am = argmin(row);
        let o: Vec<i64> = (0..3).filter(|&j| j != am).map(|j| row[j]).collect();
        // the prediction is only used where it is safely rounded
        let u = run.and_then(|r| r[i]).map(cm::u_raw).filter(|&x| cm::safe(x)).map_or(-1, |x| rint(x) as i64);
        let s1 = (o[0] != u) as u8;
        let s2 = if o[1] == u {
            0
        } else if o[1] == o[0] {
            1
        } else {
            2
        };
        sym.push(am as u8 * 6 + s1 * 3 + s2);
        if s1 == 1 {
            o1.push(o[0]);
        }
        if s2 == 2 {
            o2.push(o[1]);
        }
        target.push(row[am]);
        others.extend_from_slice(&o);
    }
    w.put(N, &sym)?;
    w.ints(N, &o1, 3)?;
    w.ints(N, &o2, 3)?;
    enc_pred(w, N, &target, &others, 2)
}

fn dec_tm(r: &mut Reader, n: usize, run: Option<&[Option<i64>]>) -> Result<Vec<i64>> {
    let sym = r.get()?;
    expect_len(&sym, n)?;
    let o1 = r.ints(3)?;
    let o2 = r.ints(3)?;
    let (mut e1, mut e2) = (o1.iter(), o2.iter());
    let mut others = Vec::with_capacity(n * 2);
    for (i, &s) in sym.iter().enumerate() {
        if s >= 18 {
            return corrupt("bad transition symbol");
        }
        let (s1, s2) = (s / 3 % 2, s % 3);
        let u = if s1 == 0 || s2 == 0 {
            match run.and_then(|r| r.get(i).copied().flatten()) {
                Some(wc) => cm::u_from_w(wc),
                None => -1,
            }
        } else {
            -1
        };
        let a = if s1 == 1 { *e1.next().ok_or(Error::Corrupt("missing transition value"))? } else { u };
        let b = match s2 {
            0 => u,
            1 => a,
            _ => *e2.next().ok_or(Error::Corrupt("missing transition value"))?,
        };
        others.push(a);
        others.push(b);
    }
    if e1.next().is_some() || e2.next().is_some() {
        return corrupt("unused transition value");
    }
    let pred = Pred::read(r)?;
    expect_len(&pred.code, n)?;
    let last = pred.apply(&others, 2)?;
    let mut t3 = Vec::with_capacity(n * 3);
    for i in 0..n {
        let am = (sym[i] / 6) as usize;
        let o = &others[i * 2..i * 2 + 2];
        t3.extend_from_slice(&o[..am]);
        t3.push(last[i]);
        t3.extend_from_slice(&o[am..]);
    }
    Ok(t3)
}

// ------------------------------------------------------------------ header

/// Fields of a Dfam `TH` line: (TaxId, TaxName, GA, TC, NC in hundredths, fdr).
type Th<'a> = (&'a [u8], &'a [u8], i64, i64, i64, &'a [u8]);

fn fmt_cents(x: i64) -> String {
    format!("{}{}.{:02}", if x < 0 { "-" } else { "" }, x.abs() / 100, x.abs() % 100)
}

fn fmt_th(tid: &[u8], name: &[u8], ga: i64, tc: i64, nc: i64, fdr: &[u8]) -> Vec<u8> {
    let mut l = b"TH    TaxId:".to_vec();
    l.extend_from_slice(tid);
    l.extend_from_slice(b"; TaxName:");
    l.extend_from_slice(name);
    l.extend_from_slice(format!("; GA:{}; TC:{}; NC:{}; fdr:", fmt_cents(ga), fmt_cents(tc), fmt_cents(nc)).as_bytes());
    l.extend_from_slice(fdr);
    l.push(b';');
    l
}

/// Parse a TH line; `None` unless it can be regenerated byte for byte.
fn parse_th(line: &[u8]) -> Option<Th<'_>> {
    fn until<'a>(s: &mut &'a [u8], sep: &[u8]) -> Option<&'a [u8]> {
        let p = s.windows(sep.len()).position(|w| w == sep)?;
        let head = &s[..p];
        *s = &s[p + sep.len()..];
        Some(head)
    }
    fn cents(t: &[u8]) -> Option<i64> {
        let (neg, d) = match t.strip_prefix(b"-") {
            Some(r) => (true, r),
            None => (false, t),
        };
        let dot = d.len().checked_sub(3)?;
        if dot == 0 || dot > 12 || d[dot] != b'.' || !d[..dot].iter().chain(&d[dot + 1..]).all(u8::is_ascii_digit) {
            return None;
        }
        let v = d.iter().filter(|&&b| b != b'.').fold(0i64, |n, &b| n * 10 + (b - b'0') as i64);
        Some(if neg { -v } else { v })
    }
    let mut s = line.strip_prefix(b"TH    TaxId:")?;
    let tid = until(&mut s, b"; TaxName:")?;
    let name = until(&mut s, b"; GA:")?;
    let ga = cents(until(&mut s, b"; TC:")?)?;
    let tc = cents(until(&mut s, b"; NC:")?)?;
    let nc = cents(until(&mut s, b"; fdr:")?)?;
    let fdr = s.strip_suffix(b";")?;
    if tid.is_empty() || !tid.iter().all(u8::is_ascii_digit) || name.contains(&b'\t') {
        return None;
    }
    if zz(ga) >= 65536 || zz(tc - ga) >= 65536 || zz(ga - nc) >= 65536 {
        return None;
    }
    (fmt_th(tid, name, ga, tc, nc, fdr) == line).then_some((tid, name, ga, tc, nc, fdr))
}

fn enc_header(w: &mut Writer, header: &[Vec<u8>]) -> Result<()> {
    const T: &str = "hdr.text";
    const H: &str = "hdr.th";
    let mut text = Vec::new();
    let (mut tax, mut fdr) = (Vec::new(), Vec::new());
    let (mut ga, mut tc, mut nc) = (Vec::new(), Vec::new(), Vec::new());
    for (i, line) in header.iter().enumerate() {
        if i > 0 {
            text.push(b'\n');
        }
        if line.as_slice() == b"\x01" {
            return model_err("reserved byte in header");
        }
        match parse_th(line) {
            Some((tid, name, g, t, n, f)) => {
                text.push(1);
                if !ga.is_empty() {
                    tax.push(b'\n');
                    fdr.push(b'\n');
                }
                tax.extend_from_slice(tid);
                tax.push(b'\t');
                tax.extend_from_slice(name);
                fdr.extend_from_slice(f);
                ga.push(zz(g));
                tc.push(zz(t - g));
                nc.push(zz(g - n));
            }
            None => text.extend_from_slice(line),
        }
    }
    w.put(T, &text)?;
    w.put(H, &tax)?;
    w.ints(H, &ga, 2)?;
    w.ints(H, &tc, 2)?;
    w.ints(H, &nc, 2)?;
    w.put(H, &fdr)
}

fn dec_header(r: &mut Reader, out: &mut Vec<u8>) -> Result<()> {
    let text = r.get()?;
    let tax = r.get()?;
    let (ga, tc, nc) = (r.ints(2)?, r.ints(2)?, r.ints(2)?);
    let fdr = r.get()?;
    let n = ga.len();
    expect_len(&tc, n)?;
    expect_len(&nc, n)?;
    let mut tax_it = tax.split(|&b| b == b'\n');
    let mut fdr_it = fdr.split(|&b| b == b'\n');
    let mut j = 0;
    for line in text.split(|&b| b == b'\n') {
        if line == b"\x01" {
            if j >= n {
                return corrupt("missing TH record");
            }
            let t = tax_it.next().ok_or(Error::Corrupt("missing TH record"))?;
            let f = fdr_it.next().ok_or(Error::Corrupt("missing TH record"))?;
            let tab = t.iter().position(|&b| b == b'\t').ok_or(Error::Corrupt("bad TH record"))?;
            let g = uzz(ga[j]);
            out.extend_from_slice(&fmt_th(&t[..tab], &t[tab + 1..], g, uzz(tc[j]) + g, g - uzz(nc[j]), f));
            j += 1;
        } else {
            out.extend_from_slice(line);
        }
        out.push(b'\n');
    }
    Ok(())
}

// ------------------------------------------------------------------ whole model

/// The model from the `HMM` line on, as it is written out.
struct Body<'a> {
    alpha: &'a [&'a [u8]],
    compo: Option<&'a [i64]>,
    ins0: &'a [i64],
    tr0: &'a [i64],
    /// M x K match emissions.
    mat: &'a [i64],
    /// M x K insert emissions.
    ins: &'a [i64],
    /// M x 7 transitions, the last node included.
    tr: &'a [i64],
    /// MAP value of each match line.
    pos: &'a [i64],
    /// Consensus symbol of each match line.
    cons: &'a [&'a [u8]],
    /// Further one-byte annotation columns, each M long.
    other: &'a [&'a [u8]],
}

/// Write the model body in standard HMMER3 layout. The encoder and the decoder both use
/// this, so the CRC the encoder stores is that of the exact text the decoder must return.
fn render_body(out: &mut Vec<u8>, b: &Body) {
    let k = b.alpha.len();
    out.extend_from_slice(b"HMM     ");
    for a in b.alpha {
        out.extend_from_slice(b"     ");
        out.extend_from_slice(a);
        out.extend_from_slice(b"   ");
    }
    out.extend_from_slice(b"\n            m->m     m->i     m->d     i->m     i->i     d->m     d->d\n");
    if let Some(c) = b.compo {
        push_row(out, b"  COMPO ", c);
    }
    push_row(out, b"        ", b.ins0);
    push_row(out, b"        ", b.tr0);
    for i in 0..b.pos.len() {
        let _ = write!(out, "{:7} ", i + 1);
        for &v in &b.mat[i * k..(i + 1) * k] {
            push_val(out, v);
        }
        let _ = write!(out, " {:6} ", b.pos[i]);
        out.extend_from_slice(b.cons[i]);
        for c in b.other {
            out.push(b' ');
            out.push(c[i]);
        }
        out.push(b'\n');
        push_row(out, b"        ", &b.ins[i * k..(i + 1) * k]);
        push_row(out, b"        ", &b.tr[i * 7..(i + 1) * 7]);
    }
    out.extend_from_slice(b"//\n");
}

fn encode_structured(text: &[u8]) -> Result<Writer> {
    let m: Model = hmmio::parse(text)?;
    let k = m.alpha.len();
    let nm = m.ann.len();
    if !dims_ok(k, nm) {
        return model_err("model too large for the structured format");
    }
    let mut w = Writer::default();
    enc_header(&mut w, &m.header)?;
    // alphabet, sizes and the few rows that may contain '*'
    let mut misc = m.alpha.join(&b' ');
    misc.push(b'\n');
    put_uv(&mut misc, k as u64);
    put_uv(&mut misc, nm as u64);
    put_uv(&mut misc, m.compo.is_some() as u64);
    let last_tr = &m.tr[(nm - 1) * 7..];
    for &x in m.compo.iter().flatten().chain(&m.ins0).chain(&m.tr0).chain(last_tr) {
        put_uv(&mut misc, (x + 1) as u64);
    }
    w.put("misc", &misc)?;
    // annotation columns: MAP, consensus, then any others
    const A: &str = "ann";
    let na = m.ann[0].len();
    if na < 2 || m.ann.iter().any(|a| a.len() != na || a[1..].iter().any(|f| f.len() != 1)) {
        return model_err("unsupported annotation columns");
    }
    let mut prev = 0i64;
    let mut map = Vec::with_capacity(nm);
    let mut pos = Vec::with_capacity(nm);
    for a in &m.ann {
        let f = &a[0];
        if f.is_empty() || f.len() > 9 || !f.iter().all(u8::is_ascii_digit) {
            return model_err("unsupported MAP field");
        }
        let v = f.iter().fold(0i64, |n, &b| n * 10 + (b - b'0') as i64);
        map.push(v - prev - 1);
        pos.push(v);
        prev = v;
    }
    w.ints(A, &map, 3)?;
    let cons: Vec<u8> = m
        .ann
        .iter()
        .enumerate()
        .map(|(i, a)| if a[1] == m.alpha[argmin(&m.mat[i * k..(i + 1) * k])] { 0 } else { a[1][0] })
        .collect();
    w.put(A, &cons)?;
    let mut other = Vec::new();
    for c in 2..na {
        if c > 2 {
            other.push(b'\n');
        }
        other.extend(m.ann.iter().map(|a| a[c][0]));
    }
    w.put(A, &other)?;
    // numbers
    let dna = m.alpha.iter().map(Vec::as_slice).eq(DNA);
    let t = &m.tr[..(nm - 1) * 7];
    let col = |from: usize, to: usize| -> Vec<i64> { t.chunks_exact(7).flat_map(|r| r[from..to].iter().copied()).collect() };
    let run = if dna {
        let run = enc_mat_dna(&mut w, &m.mat)?;
        enc_ins_dna(&mut w, &m.ins)?;
        Some(run)
    } else {
        enc_group(&mut w, "mat", &m.mat, k)?;
        enc_flagged(&mut w, "ins", &m.ins, k, &vec![INS_DEF; k])?;
        None
    };
    enc_tm(&mut w, &col(0, 3), run.as_deref())?;
    enc_flagged(&mut w, "ti", &col(3, 5), 2, &TI_DEF)?;
    enc_flagged(&mut w, "td", &col(5, 7), 2, &TD_DEF)?;
    // CRC-32 of the whole text the decoder must produce: the header lines as given, then
    // the body in standard layout. If the decoder would produce anything else, the trial
    // decode in `encode_with_info` fails and the model is stored as plain xz.
    let mut expect = Vec::with_capacity(text.len());
    for line in &m.header {
        expect.extend_from_slice(line);
        expect.push(b'\n');
    }
    let alpha: Vec<&[u8]> = m.alpha.iter().map(Vec::as_slice).collect();
    let cons: Vec<&[u8]> = m.ann.iter().map(|a| a[1].as_slice()).collect();
    let other_cols: Vec<Vec<u8>> = (2..na).map(|c| m.ann.iter().map(|a| a[c][0]).collect()).collect();
    let other_refs: Vec<&[u8]> = other_cols.iter().map(Vec::as_slice).collect();
    render_body(
        &mut expect,
        &Body {
            alpha: &alpha,
            compo: m.compo.as_deref(),
            ins0: &m.ins0,
            tr0: &m.tr0,
            mat: &m.mat,
            ins: &m.ins,
            tr: &m.tr,
            pos: &pos,
            cons: &cons,
            other: &other_refs,
        },
    );
    w.put("crc", &crc32(0, &expect).to_le_bytes())?;
    Ok(w)
}

fn push_val(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.extend_from_slice(b"        *");
        return;
    }
    // " {:>8}" of "{int}.{frac:05}", written without allocating
    let mut buf = [0u8; 32];
    let mut i = buf.len();
    let (mut int, mut frac) = (v / 100000, v % 100000);
    for _ in 0..5 {
        i -= 1;
        buf[i] = b'0' + (frac % 10) as u8;
        frac /= 10;
    }
    i -= 1;
    buf[i] = b'.';
    loop {
        i -= 1;
        buf[i] = b'0' + (int % 10) as u8;
        int /= 10;
        if int == 0 {
            break;
        }
    }
    let digits = &buf[i..];
    out.push(b' ');
    for _ in digits.len()..8 {
        out.push(b' ');
    }
    out.extend_from_slice(digits);
}

fn push_row(out: &mut Vec<u8>, prefix: &[u8], vals: &[i64]) {
    out.extend_from_slice(prefix);
    for &v in vals {
        push_val(out, v);
    }
    out.push(b'\n');
}

fn decode_structured(blob: &[u8]) -> Result<Vec<u8>> {
    let mut r = Reader::new(blob, 1);
    let mut out = Vec::with_capacity(blob.len() * 8);
    dec_header(&mut r, &mut out)?;
    let misc = r.get()?;
    let nl = misc.iter().position(|&b| b == b'\n').ok_or(Error::Corrupt("bad model description"))?;
    let alpha: Vec<&[u8]> = tokens(&misc[..nl]).collect();
    let mut rr = Reader::new(&misc, nl + 1);
    let (k, nm, has_compo) = (rr.uv()? as usize, rr.uv()? as usize, rr.uv()?);
    if k != alpha.len() || !dims_ok(k, nm) {
        return corrupt("bad model dimensions");
    }
    let mut rd = |n: usize| -> Result<Vec<i64>> { (0..n).map(|_| Ok(rr.uv()? as i64 - 1)).collect() };
    let compo = if has_compo != 0 { Some(rd(k)?) } else { None };
    let (ins0, tr0, trl) = (rd(k)?, rd(7)?, rd(7)?);
    let map = r.ints(3)?;
    expect_len(&map, nm)?;
    let cons = r.get()?;
    expect_len(&cons, nm)?;
    let other = r.get()?;
    let other: Vec<&[u8]> = if other.is_empty() { Vec::new() } else { other.split(|&b| b == b'\n').collect() };
    if other.iter().any(|c| c.len() != nm) {
        return corrupt("annotation column has the wrong length");
    }
    let n = nm - 1;
    let (mat, ins, run);
    if alpha.iter().copied().eq(DNA) {
        let (m, rn) = dec_mat_dna(&mut r, nm)?;
        mat = m;
        ins = dec_ins_dna(&mut r, nm)?;
        run = Some(rn);
    } else {
        mat = dec_group(&mut r, nm, k)?;
        ins = dec_flagged(&mut r, nm, k, &vec![INS_DEF; k])?;
        run = None;
    }
    let tm = dec_tm(&mut r, n, run.as_deref())?;
    let ti = dec_flagged(&mut r, n, 2, &TI_DEF)?;
    let td = dec_flagged(&mut r, n, 2, &TD_DEF)?;
    let mut t = Vec::with_capacity(n * 7);
    for i in 0..n {
        t.extend_from_slice(&tm[i * 3..i * 3 + 3]);
        t.extend_from_slice(&ti[i * 2..i * 2 + 2]);
        t.extend_from_slice(&td[i * 2..i * 2 + 2]);
    }
    t.extend_from_slice(&trl);
    let crc = r.get()?;
    let crc = <[u8; 4]>::try_from(crc.as_slice()).map_err(|_| Error::Corrupt("bad checksum field"))?;
    let mut pos = Vec::with_capacity(nm);
    let mut p = 0i64;
    for &d in &map {
        p += d + 1;
        pos.push(p);
    }
    let cons: Vec<&[u8]> = (0..nm)
        .map(|i| if cons[i] != 0 { std::slice::from_ref(&cons[i]) } else { alpha[argmin(&mat[i * k..(i + 1) * k])] })
        .collect();
    render_body(
        &mut out,
        &Body {
            alpha: &alpha,
            compo: compo.as_deref(),
            ins0: &ins0,
            tr0: &tr0,
            mat: &mat,
            ins: &ins,
            tr: &t,
            pos: &pos,
            cons: &cons,
            other: &other,
        },
    );
    // The CRC covers every byte returned: header, annotation and numbers.
    if u32::from_le_bytes(crc) != crc32(0, &out) {
        return Err(Error::Checksum);
    }
    Ok(out)
}

/// Which representation the encoder chose for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Structured format.
    Structured,
    /// Plain .xz, because it was smaller than the structured blob.
    PlainSmaller,
    /// Plain .xz, because the model could not be coded structurally.
    Fallback,
}

/// Details of one encode, for reporting.
pub struct Info {
    pub kind: Kind,
    /// Bytes per stream group (structured blobs only).
    pub sizes: BTreeMap<&'static str, usize>,
    /// Why the structured format was not used, if it failed.
    pub reason: Option<String>,
}

fn same_tokens(a: &[u8], b: &[u8]) -> bool {
    tokens(a).eq(tokens(b))
}

/// Compress one HMMER3 model. The result always decodes to text with the same
/// whitespace-separated fields as the input; this is checked before returning.
pub fn encode(text: &[u8]) -> Result<Vec<u8>> {
    Ok(encode_with_info(text)?.0)
}

pub fn encode_with_info(text: &[u8]) -> Result<(Vec<u8>, Info)> {
    if text.len() > MAX_TEXT {
        return model_err(&format!("model text is larger than {} MiB", MAX_TEXT >> 20));
    }
    let mut plain = vec![0u8];
    plain.extend_from_slice(&xz_encode(text)?);
    let attempt = encode_structured(text).and_then(|w| {
        let mut blob = vec![VERSION];
        blob.extend_from_slice(&w.buf);
        if !same_tokens(&decode(&blob)?, text) {
            return model_err("model does not survive a round trip");
        }
        Ok((blob, w.sizes))
    });
    Ok(match attempt {
        Ok((blob, sizes)) if blob.len() <= plain.len() => (blob, Info { kind: Kind::Structured, sizes, reason: None }),
        Ok(_) => (plain, Info { kind: Kind::PlainSmaller, sizes: BTreeMap::new(), reason: None }),
        Err(e) => (plain, Info { kind: Kind::Fallback, sizes: BTreeMap::new(), reason: Some(e.to_string()) }),
    })
}

/// Decompress a blob back to HMMER3 text.
pub fn decode(blob: &[u8]) -> Result<Vec<u8>> {
    match blob.first() {
        None => corrupt("empty blob"),
        Some(0) => xz_decode(&blob[1..]),
        Some(&VERSION) => decode_structured(blob),
        Some(&v) => Err(Error::Unsupported(v)),
    }
}

#[cfg(test)]
mod hostile {
    //! Crafted blobs must fail cleanly and quickly, without huge allocations.
    use super::*;

    /// A structured blob up to and including the model description, with an empty header.
    fn start(alpha_len: usize, k: usize, nm: usize) -> Writer {
        let mut w = Writer::default();
        w.put("t", b"HMMER3/f").unwrap();
        w.put("t", b"").unwrap();
        for _ in 0..3 {
            w.ints("t", &[], 2).unwrap();
        }
        w.put("t", b"").unwrap();
        let mut misc: Vec<u8> = (0..alpha_len).flat_map(|i| [b'a' + (i % 26) as u8, b' ']).collect();
        misc.push(b'\n');
        put_uv(&mut misc, k as u64);
        put_uv(&mut misc, nm as u64);
        put_uv(&mut misc, 0);
        for _ in 0..k.min(300) + 14 {
            put_uv(&mut misc, 1);
        }
        w.put("t", &misc).unwrap();
        w
    }

    fn blob(w: Writer) -> Vec<u8> {
        let mut b = vec![VERSION];
        b.extend_from_slice(&w.buf);
        b
    }

    #[test]
    fn rejects_alphabet_over_255() {
        assert!(decode(&blob(start(300, 300, 10))).is_err());
    }

    #[test]
    fn rejects_huge_dimensions() {
        assert!(decode(&blob(start(20, 20, 50_000_000))).is_err());
    }

    #[test]
    fn checks_row_count_before_allocating() {
        // A valid protein-sized model description, then a 40 MB argmin stream that packs
        // to a few KB. Allocating from its length would need 40M x 19 x 8 bytes.
        let nm = 1000;
        let mut w = start(20, 20, nm);
        w.ints("ann", &vec![0; nm], 3).unwrap();
        w.put("ann", &vec![b'a'; nm]).unwrap();
        w.put("ann", b"").unwrap();
        w.put("mat", &vec![0u8; 40 << 20]).unwrap();
        w.put("mat", &vec![128u8; 40 << 20]).unwrap();
        w.ints("mat", &[], 3).unwrap();
        let b = blob(w);
        assert!(b.len() < 100_000, "{}", b.len());
        assert!(decode(&b).is_err());
    }

    #[test]
    fn stream_budget_is_enforced() {
        // 80 MB of header text in one stream: over the per-blob limit.
        let mut w = Writer::default();
        w.put("t", &vec![b'x'; 80 << 20]).unwrap();
        assert!(matches!(decode(&blob(w)), Err(Error::Corrupt(_))));
    }

    #[test]
    fn xz_output_is_limited() {
        let mut b = vec![0u8];
        b.extend_from_slice(&xz_encode(&vec![b'\n'; MAX_TEXT + 1]).unwrap());
        assert!(b.len() < 100_000, "{}", b.len());
        assert!(matches!(decode(&b), Err(Error::Corrupt(_))));
    }

    #[test]
    fn oversized_text_is_refused_by_the_encoder() {
        assert!(encode(&vec![b'\n'; MAX_TEXT + 1]).is_err());
    }
}

#[cfg(test)]
mod format_tests {
    use super::push_val;

    #[test]
    fn push_val_matches_hmmer_layout() {
        for v in [
            0,
            1,
            9,
            99_999,
            100_000,
            123_456,
            1_386_290,
            9_999_999,
            10_000_000,
            123_456_789,
            98_765_432_101,
        ] {
            let mut out = Vec::new();
            push_val(&mut out, v);
            let want = format!(" {:>8}", format!("{}.{:05}", v / 100000, v % 100000));
            assert_eq!(String::from_utf8(out).unwrap(), want, "value {v}");
        }
        let mut out = Vec::new();
        push_val(&mut out, -1);
        assert_eq!(out, b"        *");
    }
}
