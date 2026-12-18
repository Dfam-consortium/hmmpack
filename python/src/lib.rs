//! Python bindings for hmmpack: `import pyhmmpack`.
//!
//! ```python
//! import pyhmmpack
//! blob = pyhmmpack.encode(open("model.hmm", "rb").read())
//! text = pyhmmpack.decode(blob)
//! ```
//!
//! Both functions take and return `bytes` and release the GIL while they work, so
//! threads can encode or decode in parallel. Errors raise `pyhmmpack.HmmpackError`
//! (a `ValueError`).

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

create_exception!(
    pyhmmpack,
    HmmpackError,
    PyValueError,
    "A model or blob hmmpack cannot handle."
);

fn err(e: hmmpack::Error) -> PyErr {
    HmmpackError::new_err(e.to_string())
}

/// Compress one HMMER3 text model; the blob is checked to decode to the input.
#[pyfunction]
fn encode<'py>(py: Python<'py>, text: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let blob = py.detach(|| hmmpack::encode(text)).map_err(err)?;
    Ok(PyBytes::new(py, &blob))
}

/// HMMER3 text of one blob written by encode().
#[pyfunction]
fn decode<'py>(py: Python<'py>, blob: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let text = py.detach(|| hmmpack::decode(blob)).map_err(err)?;
    Ok(PyBytes::new(py, &text))
}

#[pymodule]
fn pyhmmpack(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add("HmmpackError", m.py().get_type::<HmmpackError>())?;
    m.add("FORMAT_VERSION", hmmpack::VERSION)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
