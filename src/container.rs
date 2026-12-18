//! Byte-level container: varints, LZMA-packed streams and integer arrays.

use std::collections::BTreeMap;

use liblzma::stream::{Action, Check, Filters, LzmaOptions, PRESET_EXTREME, Status, Stream};

use crate::{Error, Result};

pub fn put_uv(out: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        out.push((n & 0x7f) as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

/// LZMA literal/position parameters (lc, lp, pb) by stream tag.
fn lz_params(tag: u8) -> (u32, u32, u32) {
    match tag {
        1 => (0, 0, 0),
        2 => (3, 0, 0),
        _ => (0, 2, 2),
    }
}

fn lz_filters(tag: u8, n: usize, preset: u32) -> Result<Filters> {
    let (lc, lp, pb) = lz_params(tag);
    let mut opts = LzmaOptions::new_preset(preset).map_err(lz_err)?;
    opts.literal_context_bits(lc).literal_position_bits(lp).position_bits(pb).dict_size(n.max(4096) as u32);
    let mut f = Filters::new();
    f.lzma1(&opts);
    Ok(f)
}

fn lz_err(e: liblzma::stream::Error) -> Error {
    Error::Lzma(e.to_string())
}

fn run_encoder(mut stream: Stream, input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() / 3 + 128);
    let mut consumed = 0;
    loop {
        if out.capacity() == out.len() {
            out.reserve(out.len().max(4096));
        }
        let before = stream.total_in();
        let status = stream.process_vec(&input[consumed..], &mut out, Action::Finish).map_err(lz_err)?;
        consumed += (stream.total_in() - before) as usize;
        if status == Status::StreamEnd {
            return Ok(out);
        }
    }
}

fn lz_raw_encode(data: &[u8], tag: u8) -> Result<Vec<u8>> {
    if data.len() > u32::MAX as usize / 2 {
        return Err(Error::Model("stream too large".into()));
    }
    let filters = lz_filters(tag, data.len(), 9 | PRESET_EXTREME)?;
    run_encoder(Stream::new_raw_encoder(&filters).map_err(lz_err)?, data)
}

fn lz_raw_decode(data: &[u8], tag: u8, n: usize) -> Result<Vec<u8>> {
    let filters = lz_filters(tag, n, 6)?;
    let mut stream = Stream::new_raw_decoder(&filters).map_err(lz_err)?;
    // Grow as data arrives: `n` comes from the blob and may be wrong if it is damaged.
    let mut out = Vec::with_capacity(n.min(1 << 20) + 64);
    let mut consumed = 0;
    loop {
        if out.capacity() == out.len() {
            out.reserve(out.len().max(4096));
        }
        let (bi, bo) = (stream.total_in(), stream.total_out());
        let status = stream.process_vec(&data[consumed..], &mut out, Action::Finish).map_err(lz_err)?;
        consumed += (stream.total_in() - bi) as usize;
        if out.len() > n {
            return Err(Error::Corrupt("LZMA stream longer than declared"));
        }
        if status == Status::StreamEnd {
            break;
        }
        if stream.total_in() == bi && stream.total_out() == bo {
            return Err(Error::Corrupt("truncated LZMA stream"));
        }
    }
    if out.len() != n {
        return Err(Error::Corrupt("LZMA stream shorter than declared"));
    }
    Ok(out)
}

/// Most bytes one blob may decode to: the model text of a plain blob, or all streams of a
/// structured blob together. Real models are far smaller (largest seen: 5.6 MB), and the
/// limit keeps a damaged or crafted blob from making the decoder allocate without bound.
pub const MAX_TEXT: usize = 64 << 20;

/// Memory limit for the xz decoder (preset 9e needs about 65 MiB).
const XZ_MEMLIMIT: u64 = 128 << 20;

/// Plain .xz (preset 9 extreme) of a whole model: the fallback representation.
pub fn xz_encode(data: &[u8]) -> Result<Vec<u8>> {
    run_encoder(Stream::new_easy_encoder(9 | PRESET_EXTREME, Check::Crc64).map_err(lz_err)?, data)
}

pub fn xz_decode(data: &[u8]) -> Result<Vec<u8>> {
    let mut stream = Stream::new_stream_decoder(XZ_MEMLIMIT, 0).map_err(lz_err)?;
    let mut out = Vec::with_capacity((data.len() * 6 + 4096).min(MAX_TEXT + 1));
    let mut consumed = 0;
    loop {
        if out.capacity() == out.len() {
            out.reserve(out.len().max(4096).min(MAX_TEXT + 1 - out.len()));
        }
        let (bi, bo) = (stream.total_in(), stream.total_out());
        let status = stream.process_vec(&data[consumed..], &mut out, Action::Finish).map_err(lz_err)?;
        consumed += (stream.total_in() - bi) as usize;
        if out.len() > MAX_TEXT {
            return Err(Error::Corrupt("decoded model larger than the size limit"));
        }
        if status == Status::StreamEnd {
            return Ok(out);
        }
        if stream.total_in() == bi && stream.total_out() == bo && out.len() < out.capacity() {
            return Err(Error::Corrupt("truncated xz stream"));
        }
    }
}

/// One stream: raw, or the smallest of the LZMA variants named by `tags`.
fn pack(data: &[u8], tags: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    if data.is_empty() {
        put_uv(&mut out, 0);
        return Ok(out);
    }
    let mut best: Option<(u8, Vec<u8>)> = None;
    if data.len() > 8 {
        for &t in tags {
            let c = lz_raw_encode(data, t)?;
            if c.len() < best.as_ref().map_or(data.len(), |b| b.1.len()) {
                best = Some((t, c));
            }
        }
    }
    match best {
        None => {
            put_uv(&mut out, data.len() as u64 * 4);
            out.extend_from_slice(data);
        }
        Some((t, c)) => {
            put_uv(&mut out, data.len() as u64 * 4 + t as u64);
            put_uv(&mut out, c.len() as u64);
            out.extend_from_slice(&c);
        }
    }
    Ok(out)
}

#[derive(Default)]
pub struct Writer {
    pub buf: Vec<u8>,
    /// Bytes written per named group (for reporting).
    pub sizes: BTreeMap<&'static str, usize>,
}

impl Writer {
    fn add(&mut self, name: &'static str, blob: &[u8]) {
        self.buf.extend_from_slice(blob);
        *self.sizes.entry(name).or_default() += blob.len();
    }

    pub fn put(&mut self, name: &'static str, data: &[u8]) -> Result<()> {
        let p = pack(data, &[1, 2])?;
        self.add(name, &p);
        Ok(())
    }

    /// Non-negative integers below 2^(8*nbytes): byte planes, or interleaved 4-byte
    /// records, whichever is smaller.
    pub fn ints(&mut self, name: &'static str, a: &[i64], nbytes: usize) -> Result<()> {
        let limit = 1i64 << (8 * nbytes);
        if a.iter().any(|&v| v < 0 || v >= limit) {
            return Err(Error::Model(format!("value out of range in {name}")));
        }
        let mut planes = vec![0u8];
        for b in (0..nbytes).rev() {
            let plane: Vec<u8> = a.iter().map(|&v| (v >> (8 * b)) as u8).collect();
            planes.extend_from_slice(&pack(&plane, &[1, 2])?);
        }
        let mut rec = Vec::with_capacity(a.len() * 4);
        for &v in a {
            rec.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let mut inter = vec![1u8];
        inter.extend_from_slice(&pack(&rec, &[3])?);
        // lengths include the one-byte mode prefix on both sides
        if planes.len() <= inter.len() { self.add(name, &planes) } else { self.add(name, &inter) }
        Ok(())
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Bytes the remaining streams may still decode to (see [`MAX_TEXT`]).
    budget: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8], pos: usize) -> Self {
        Reader { buf, pos, budget: MAX_TEXT }
    }

    pub fn uv(&mut self) -> Result<u64> {
        let (mut n, mut s) = (0u64, 0u32);
        loop {
            let c = *self.buf.get(self.pos).ok_or(Error::Corrupt("truncated blob"))?;
            self.pos += 1;
            if s > 56 {
                return Err(Error::Corrupt("varint too long"));
            }
            n |= ((c & 0x7f) as u64) << s;
            s += 7;
            if c < 0x80 {
                return Ok(n);
            }
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or(Error::Corrupt("truncated blob"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub fn get(&mut self) -> Result<Vec<u8>> {
        let h = self.uv()?;
        let (n, tag) = ((h >> 2) as usize, (h & 3) as u8);
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > self.budget {
            return Err(Error::Corrupt("blob decodes to more than the size limit"));
        }
        self.budget -= n;
        if tag == 0 {
            return Ok(self.take(n)?.to_vec());
        }
        let cl = self.uv()? as usize;
        let data = self.take(cl)?;
        lz_raw_decode(data, tag, n)
    }

    pub fn ints(&mut self, nbytes: usize) -> Result<Vec<i64>> {
        let mode = self.take(1)?[0];
        if mode != 0 {
            let d = self.get()?;
            if d.len() % 4 != 0 {
                return Err(Error::Corrupt("bad integer stream"));
            }
            return Ok(d.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64).collect());
        }
        let mut a: Vec<i64> = Vec::new();
        for (i, b) in (0..nbytes).rev().enumerate() {
            let p = self.get()?;
            if i == 0 {
                a = vec![0; p.len()];
            } else if p.len() != a.len() {
                return Err(Error::Corrupt("integer planes differ in length"));
            }
            for (v, &x) in a.iter_mut().zip(&p) {
                *v += (x as i64) << (8 * b);
            }
        }
        Ok(a)
    }
}

/// CRC-32 (IEEE, as zlib), eight bytes at a time ("slicing-by-8").
pub fn crc32(mut crc: u32, data: &[u8]) -> u32 {
    static TABLES: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();
    let t = TABLES.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256 {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            t[0][i] = c;
        }
        for i in 0..256 {
            for k in 1..8 {
                t[k][i] = (t[k - 1][i] >> 8) ^ t[0][(t[k - 1][i] & 0xff) as usize];
            }
        }
        t
    });
    crc = !crc;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = crc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = t[7][(lo & 0xff) as usize]
            ^ t[6][((lo >> 8) & 0xff) as usize]
            ^ t[5][((lo >> 16) & 0xff) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xff) as usize]
            ^ t[2][((hi >> 8) & 0xff) as usize]
            ^ t[1][((hi >> 16) & 0xff) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = t[0][((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::crc32;

    /// Bit-at-a-time CRC-32, the definition.
    fn crc32_bitwise(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    0xedb8_8320 ^ (crc >> 1)
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    #[test]
    fn crc32_matches_definition() {
        assert_eq!(crc32(0, b"123456789"), 0xcbf4_3926); // the standard check value
        let data: Vec<u8> = (0..4099u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for n in [0, 1, 7, 8, 9, 15, 16, 17, 100, 4099] {
            assert_eq!(
                crc32(0, &data[..n]),
                crc32_bitwise(&data[..n]),
                "length {n}"
            );
        }
        // incremental use gives the same result as one call
        assert_eq!(
            crc32(crc32(0, &data[..1001]), &data[1001..]),
            crc32_bitwise(&data)
        );
    }
}
