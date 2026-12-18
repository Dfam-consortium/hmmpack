# Changelog

## 0.1.1

- Decoding is about 2.7x faster: numbers are formatted without allocating, and the
  CRC-32 is computed eight bytes at a time. Blobs and the API are unchanged; every
  decoded model is byte-identical to 0.1.0.
- Python bindings: `pip install pyhmmpack` (`encode` and `decode`, bytes to bytes, GIL
  released). Built from `python/`; same version as the crate.
- CLI: `hmmpack verify ... | head` no longer panics when the reader stops early.

## 0.1.0

First release.
