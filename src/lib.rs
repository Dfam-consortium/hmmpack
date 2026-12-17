//! Compact, lossless compression of single HMMER3 profile HMMs.
//!
//! Each model becomes one self-contained blob, with no state shared between models, so
//! blobs can be stored one per row in a database. Decoding gives back HMMER3 text with
//! exactly the same numbers and fields; the layout of numeric lines is the standard
//! HMMER3 one.
//!
//! ```no_run
//! let text = std::fs::read("model.hmm").unwrap();
//! let blob = hmmpack::encode(&text).unwrap();
//! assert_eq!(hmmpack::decode(&blob).unwrap(), text);
//! ```
//!
//! # Determinism
//!
//! The decoder recomputes part of each model from HMMER's Dirichlet prior. All floating
//! point it uses comes from [`math`], which is built only from exactly specified IEEE 754
//! operations, so a blob decodes to the same values on every platform. A CRC-32 of the
//! complete decoded text is verified as a last line of defence.

// Index loops mirror the reference implementation's array arithmetic.
#![allow(clippy::needless_range_loop)]

pub mod codec;
mod container;
mod countmodel;
pub mod hmmio;
pub mod math;
mod prior;

pub use codec::{Info, Kind, VERSION, decode, encode, encode_with_info};
pub use hmmio::Model;

/// Parse one model from either HMMER3 text or a blob written by [`encode`].
///
/// Text is recognised by its `HMMER3` first line; anything else is treated as a blob.
/// Numbers are returned exactly as stored, as -ln(p) scaled by 1e5, so a packed model
/// and its original text give identical results.
pub fn load_model(data: &[u8]) -> Result<Model> {
    if data.starts_with(b"HMMER3") { hmmio::parse(data) } else { hmmio::parse(&decode(data)?) }
}

#[derive(Debug)]
pub enum Error {
    /// The blob is damaged or truncated.
    Corrupt(&'static str),
    /// The decoded numbers do not match the checksum stored in the blob.
    Checksum,
    /// The blob was written in a format version this build does not know.
    Unsupported(u8),
    /// The model text cannot be coded structurally (the encoder falls back to plain .xz).
    Model(String),
    /// Error reported by liblzma.
    Lzma(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Corrupt(m) => write!(f, "corrupt blob: {m}"),
            Error::Checksum => write!(f, "checksum mismatch: decoded values differ from those encoded"),
            Error::Unsupported(v) => write!(f, "unsupported format version {v}"),
            Error::Model(m) => write!(f, "unsupported model: {m}"),
            Error::Lzma(m) => write!(f, "LZMA error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
