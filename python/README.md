# pyhmmpack

Python bindings for [hmmpack](..): `encode` and `decode` one HMMER3 model.

```python
import pyhmmpack

blob = pyhmmpack.encode(open("model.hmm", "rb").read())   # bytes -> bytes
text = pyhmmpack.decode(blob)                             # bytes -> bytes
```

Both release the GIL, so a thread pool encodes or decodes in parallel. A damaged or
unknown blob raises `pyhmmpack.HmmpackError` (a `ValueError`). `pyhmmpack.FORMAT_VERSION`
is the structured blob format this build writes.

Build and install into the active virtual environment (needs Rust 1.85+ and
[maturin](https://www.maturin.rs)):

```sh
cd python
maturin develop --release        # or: maturin build --release (a wheel, abi3, Python 3.9+)
python -m unittest discover -s tests
```

Not published to PyPI yet.
