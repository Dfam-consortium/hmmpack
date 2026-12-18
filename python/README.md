# pyhmmpack

Python bindings for [hmmpack](https://github.com/Dfam-consortium/hmmpack): `encode` and `decode` one HMMER3 model.

```python
import pyhmmpack

blob = pyhmmpack.encode(open("model.hmm", "rb").read())   # bytes -> bytes
text = pyhmmpack.decode(blob)                             # bytes -> bytes
```

Both release the GIL, so a thread pool encodes or decodes in parallel. A damaged or
unknown blob raises `pyhmmpack.HmmpackError` (a `ValueError`). `pyhmmpack.FORMAT_VERSION`
is the structured blob format this build writes.

Install from PyPI (wheels for Linux x86_64/aarch64 and macOS; Python 3.9+):

```sh
pip install pyhmmpack
```

Or build and install from a clone into the active virtual environment (needs Rust 1.85+
and [maturin](https://www.maturin.rs)):

```sh
cd python
maturin develop --release        # or: maturin build --release (a wheel, abi3, Python 3.9+)
python -m unittest discover -s tests
```

The package version follows the hmmpack crate. Licence: CC0-1.0, except the
fdlibm-derived `exp`/`log` (Sun notice); see `LICENSE.txt`.
