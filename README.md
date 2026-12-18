# hmmpack

Compact, lossless compression of single HMMER3 profile HMMs.

Each model becomes one self-contained blob with no state shared between models, so
blobs can be stored one per row in a database. Decoding returns HMMER3 text with
exactly the same numbers and fields as the input.

## Results

Sizes are totals over per-model blobs; gzip and xz are also applied per model.

| Set | Models | Text | gzip -9 | xz -9e | hmmpack |
|---|---|---|---|---|---|
| Dfam 4.0 human (DNA) | 1,401 | 337 MB | 77.8 MB | 58.6 MB | 30.9 MB |
| Dfam 4.0 zebrafish (DNA) | 1,720 | 848 MB | 102.4 MB | 71.5 MB | 31.9 MB |
| Dfam 4.0 all curated (DNA) | 30,621 | 11,151 MB | 1,608 MB | 1,158 MB | 538 MB |
| Pfam-A (protein) | 24,736 | 1,879 MB | 350 MB | 270 MB | 241 MB |

Every model in these sets decodes to byte-identical text.

## Usage

```sh
cargo install hmmpack                # or, from a clone: cargo build --release

hmmpack encode model.hmm model.hmmz
hmmpack decode model.hmmz model.hmm
hmmpack verify models.hmm            # round-trip every model in a file, report sizes
```

As a library (`cargo add hmmpack`):

```rust
let blob = hmmpack::encode(&text)?;      // Vec<u8>
let text = hmmpack::decode(&blob)?;      // Vec<u8>
```

From Python (`pip install pyhmmpack`; see [python/README.md](python/README.md)):

```python
import pyhmmpack
blob = pyhmmpack.encode(text)            # bytes -> bytes
text = pyhmmpack.decode(blob)
```

`encode` checks that the blob decodes to the input before returning it. A model that
cannot be coded structurally, or that plain `.xz` compresses better, is stored as plain
`.xz` inside the blob, so a blob is never larger than `xz -9e` plus one byte.

Limits: a model's text may be at most 64 MiB (the largest Dfam model is under 6 MB). The
decoder enforces the same limit on what a blob may expand to, so a damaged or crafted
blob gives an error rather than an unbounded allocation.

## What "lossless" means here

* Header lines are kept byte for byte.
* Every number and annotation field is kept exactly.
* Numeric lines are written back in the standard HMMER3 layout. Files written by
  `hmmbuild` come back byte-identical; a file with non-standard spacing comes back with
  standard spacing.

## How it works

* Probabilities are held as integers (-ln p x 10^5) in separate streams, each
  compressed with LZMA.
* Every probability row sums to one, so one value per row is predicted from the others
  and only a residual of -1, 0 or +1 is stored.
* Rows equal to hmmbuild's prior-only defaults (insert emissions, insert and delete
  transitions) cost one bit.
* DNA match columns whose seed alignment contained only one or two distinct letters are
  fully determined by hmmbuild's mixture Dirichlet prior plus the column weight (and the
  split between the two letters). Those columns are stored as one or two numbers, and
  the column weight also predicts the match-to-insert and match-to-delete values where
  no indel was observed.

The prior is used only as a predictor. A model built with a different prior, or by a
future hmmbuild, still round-trips; it just compresses less well.

## Determinism

The decoder recomputes part of each model with `exp`, `log` and log-gamma. A system math
library does not guarantee the same last bit on every platform, so hmmpack has its own
implementations (`src/math.rs`) built only from IEEE 754 add, subtract, multiply and
divide, which are exactly specified. Three further safeguards:

* The encoder only relies on a recomputed value when its unrounded result is well away
  from a rounding boundary; otherwise it stores the value explicitly.
* Each structured blob carries a CRC-32 of the complete decoded text: header lines,
  annotation and numbers. A mismatch is an error; the decoder never returns text that
  differs from what the encoder checked.
* The test suite pins the bit-level output of the math functions and decodes reference
  blobs.

The constants in `src/prior.rs` and `src/countmodel.rs`, and the functions in
`src/math.rs`, are part of the format. Changing any of them requires a new format
version.

## Format

Byte 0 of a blob is 0 for plain `.xz` or the structured format version (currently 2).
The structured layout is defined by `src/codec.rs`.

## Limitations

* The prior model is implemented for DNA only. Protein models use the generic path and
  gain much less.
* Encoding is slow (about 0.3 to 2.5 s per model), because each stream is compressed
  several ways and the smallest kept. Decoding is fast: about 3 to 7 ms per Dfam model
  on one thread (human set 3.2 ms, zebrafish 6.8 ms; hmmpack 0.1.1).
* Only HMMER3 ASCII text is supported, not binary or pressed files.

## Licence

CC0 1.0 Universal; see [LICENSE](LICENSE). The `exp` and `log` routines in
`src/math.rs` follow fdlibm and keep its Sun Microsystems notice, which permits free
use provided the notice is preserved.
