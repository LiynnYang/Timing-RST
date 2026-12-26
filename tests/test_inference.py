"""Run from the repo root with python -m unittest discover -s tests.
The full trajectory check is opt-in and requires CUDA and the ten checkpoints."""

import os
import unittest
import numpy as np
from models.inference.data import inputs


class InputTests(unittest.TestCase):
    def test_variable_degrees(self):
        for d in [5, 30, 45, 80, 100, 500, 1000]:
            x = inputs(d, 2, 100, "uniform", None)
            self.assertEqual(x.shape, (2, d, 2))
            self.assertEqual(x.dtype, np.float32)


@unittest.skipUnless(
    os.environ.get("TIMING_RST_FULL") == "1",
    "set TIMING_RST_FULL=1 for CUDA regression",
)
class Regression(unittest.TestCase):
    def test_all_views(self):
        import torch
        from models.inference import decoder, incremental
        from models.inference.augmentation import decode
        from models.inference.runtime import load_model, verify

        x = inputs(30, 500, 830000, "uniform", None)
        with torch.inference_mode():
            for j in range(10):
                w = j / 10
                model = load_model(w)
                results = []
                sequences = []
                for fn in [decoder.greedy, incremental.greedy]:
                    raw = []

                    def capture(net, z, stats=None):
                        pred = fn(net, z)
                        raw.append(pred)
                        return pred

                    edges, scores, _, ms = decode(
                        model, x, w, 8, 1000, predictor=capture
                    )
                    sequences.append(torch.cat(raw).cpu().numpy())
                    results.append((edges, scores))
                self.assertEqual(len(sequences[0]), 4000)
                np.testing.assert_array_equal(*sequences)
                for pair in zip(*results):
                    np.testing.assert_array_equal(*pair)
                verify(x, edges, scores)
                if os.environ.get("TIMING_RST_REFERENCE"):
                    with np.load(
                        os.path.join(os.environ["TIMING_RST_REFERENCE"], f"t8_{w}.npz")
                    ) as ref:
                        np.testing.assert_array_equal(ref["edges"], edges)
                        np.testing.assert_array_equal(ref["scores"], scores)
                print("passed", w, len(sequences[0]), scores.mean(0), flush=True)
