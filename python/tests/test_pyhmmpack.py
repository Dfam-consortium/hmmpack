"""pyhmmpack: the Python bindings decode the crate's reference blobs and round-trip models.

Run (after `maturin develop` in python/):  python -m unittest discover -s python/tests
"""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import pyhmmpack

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "data")
CASES = ["dfam_danio", "dfam_human", "pfam_plain", "pfam_structured"]


def read(name):
    with open(os.path.join(DATA, name), "rb") as fh:
        return fh.read()


class TestPyhmmpack(unittest.TestCase):
    def test_decodes_reference_blobs(self):
        for case in CASES:
            self.assertEqual(pyhmmpack.decode(read(case + ".hmmz")), read(case + ".hmm"), case)

    def test_encode_matches_reference_blobs(self):
        for case in CASES:
            self.assertEqual(pyhmmpack.encode(read(case + ".hmm")), read(case + ".hmmz"), case)

    def test_round_trip_in_threads(self):
        texts = [read(c + ".hmm") for c in CASES] * 2
        with ThreadPoolExecutor(4) as pool:
            blobs = list(pool.map(pyhmmpack.encode, texts))
            self.assertEqual(list(pool.map(pyhmmpack.decode, blobs)), texts)

    def test_damaged_blob_raises(self):
        blob = bytearray(read("dfam_human.hmmz"))
        for bad in (b"", bytes(blob[:20]), bytes(blob[:-1] + bytes([blob[-1] ^ 1]))):
            with self.assertRaises(pyhmmpack.HmmpackError):
                pyhmmpack.decode(bad)
        self.assertTrue(issubclass(pyhmmpack.HmmpackError, ValueError))

    def test_not_a_model_raises_or_falls_back(self):
        # text hmmpack cannot code structurally is stored as plain .xz, so it still round-trips
        blob = pyhmmpack.encode(b"not an HMM\n")
        self.assertEqual(pyhmmpack.decode(blob), b"not an HMM\n")

    def test_version(self):
        self.assertEqual(pyhmmpack.FORMAT_VERSION, 2)


if __name__ == "__main__":
    unittest.main()
