"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_zero_level_keeps_everything(self):
        prob = np.array([[0.6, 0.4], [0.1, 0.9]])
        self.assertEqual(selective(prob, np.array([0, 1]), np.array([0, 1]), 0.0), (1.0, 1.0))

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
