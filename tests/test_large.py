"""Optional CUDA smoke checks and deterministic input validation."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
import numpy as np
from models.inference.data import inputs


class Cases(unittest.TestCase):
    def test_infer_degree_and_reject_invalid(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.npy"
            x = inputs(80, 1, 9, "uniform", None)
            np.save(path, x[0])
            np.testing.assert_array_equal(x, inputs(None, 1, 9, "uniform", path))
            with self.assertRaises(ValueError):
                inputs(1000, 1, 9, "uniform", path)
            x[:, 1] = x[:, 0]
            np.save(path, x)
            with self.assertRaises(ValueError):
                inputs(None, 1, 9, "uniform", path)

    @unittest.skipUnless(
        os.environ.get("TIMING_RST_LARGE") == "1",
        "requires CUDA, compiled modules and checkpoint",
    )
    def test_large(self):
        from large.runner import run
        from models.inference.runtime import load_model, verify

        model = load_model(0.5)
        for d in (80, 100, 500, 1000):
            for kind in ("uniform", "cluster"):
                x = inputs(d, 2, 720000, kind, None)
                for mode in ("basement", "enhancement"):
                    with self.subTest(degree=d, kind=kind, mode=mode):
                        args = SimpleNamespace(
                            mode=mode, capacity=45, weight=0.5, batch=13
                        )
                        edges, scores, ms, stats = run(model, x, kind, args)
                        verify(x, edges, scores)
                        self.assertLessEqual(stats["max_block"], args.capacity)
                        self.assertGreater(
                            stats["sparse_rows"] + stats["fallback_rows"], 0
                        )
                        if mode == "basement":
                            self.assertEqual(stats["cpu_n"], 0)
                        print(mode, kind, d, stats["max_block"], ms, flush=True)
