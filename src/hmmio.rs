//! Minimal HMMER3 text parser.

use crate::{Error, Result};

/// One parsed model. Probabilities are -ln(p) scaled by 1e5; `*` is -1.
pub struct Model {
    pub header: Vec<Vec<u8>>,
    pub alpha: Vec<Vec<u8>>,
    pub compo: Option<Vec<i64>>,
    pub ins0: Vec<i64>,
    pub tr0: Vec<i64>,
    /// M x K match emissions.
    pub mat: Vec<i64>,
    /// M x K insert emissions.
    pub ins: Vec<i64>,
    /// M x 7 transitions.
    pub tr: Vec<i64>,
    /// Annotation fields that follow the match emissions on each match line.
    pub ann: Vec<Vec<Vec<u8>>>,
}

fn bad(msg: &str) -> Error {
    Error::Model(msg.to_string())
}

pub fn tokens(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    line.split(|b| b.is_ascii_whitespace()).filter(|t| !t.is_empty())
}

/// `1.38629` -> 138629, `*` -> -1. Exactly five decimals are required.
fn fx(tok: &[u8]) -> Result<i64> {
    if tok == b"*" {
        return Ok(-1);
    }
    let dot = tok.iter().position(|&b| b == b'.').ok_or_else(|| bad("number without decimal point"))?;
    let (ip, dp) = (&tok[..dot], &tok[dot + 1..]);
    if ip.is_empty() || ip.len() > 9 || dp.len() != 5 || !ip.iter().chain(dp).all(u8::is_ascii_digit) {
        return Err(bad("unsupported number format"));
    }
    let num = |s: &[u8]| s.iter().fold(0i64, |n, &b| n * 10 + (b - b'0') as i64);
    Ok(num(ip) * 100000 + num(dp))
}

fn row(line: &[u8], want: usize) -> Result<Vec<i64>> {
    let v = tokens(line).map(fx).collect::<Result<Vec<i64>>>()?;
    if v.len() != want {
        return Err(bad("unexpected number of fields"));
    }
    Ok(v)
}

pub fn parse(text: &[u8]) -> Result<Model> {
    let lines: Vec<&[u8]> = text.split(|&b| b == b'\n').collect();
    let line = |i: usize| lines.get(i).copied().ok_or_else(|| bad("truncated model"));
    let mut i = 0;
    let mut header = Vec::new();
    while !line(i)?.starts_with(b"HMM ") {
        header.push(line(i)?.to_vec());
        i += 1;
    }
    let alpha: Vec<Vec<u8>> = tokens(line(i)?).skip(1).map(<[u8]>::to_vec).collect();
    let k = alpha.len();
    if !(2..=255).contains(&k) {
        return Err(bad("unsupported alphabet size"));
    }
    i += 2;
    let mut compo = None;
    if tokens(line(i)?).next() == Some(&b"COMPO"[..]) {
        let l = line(i)?;
        let start = l.windows(5).position(|w| w == b"COMPO").unwrap() + 5;
        compo = Some(row(&l[start..], k)?);
        i += 1;
    }
    let ins0 = row(line(i)?, k)?;
    let tr0 = row(line(i + 1)?, 7)?;
    i += 2;
    let (mut mat, mut ins, mut tr, mut ann) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    while !line(i)?.starts_with(b"//") {
        let t: Vec<&[u8]> = tokens(line(i)?).collect();
        if t.len() < 1 + k {
            return Err(bad("short match line"));
        }
        for x in &t[1..1 + k] {
            mat.push(fx(x)?);
        }
        ann.push(t[1 + k..].iter().map(|s| s.to_vec()).collect());
        ins.extend(row(line(i + 1)?, k)?);
        tr.extend(row(line(i + 2)?, 7)?);
        i += 3;
    }
    if ann.is_empty() {
        return Err(bad("model has no match states"));
    }
    Ok(Model { header, alpha, compo, ins0, tr0, mat, ins, tr, ann })
}

/// Split a file of concatenated models into the text of each (`HMMER3` line through `//`).
pub fn split_models(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut pos = 0;
    while pos < data.len() {
        let end = data[pos..].iter().position(|&b| b == b'\n').map_or(data.len(), |e| pos + e + 1);
        let line = &data[pos..end];
        if line.starts_with(b"HMMER3") {
            start = Some(pos);
        } else if line.starts_with(b"//") {
            if let Some(s) = start.take() {
                out.push(&data[s..end]);
            }
        }
        pos = end;
    }
    out
}
