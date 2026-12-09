"""
Testy metryk z metrics.py: przykład liczony ręcznie oraz zgodność ze scikit-learn.
"""

import unittest

import numpy as np
from sklearn import metrics as skm

from metrics import adjusted_rand_index, purity, silhouette_score


class TestMetrics(unittest.TestCase):

    def test_ari_hand_example(self):
        """
        Prawdziwe [0,0,1,1], przewidziane [0,0,1,2]:
        zgodne pary = 1, oczekiwane = 2*1/6, maksimum = 1.5,
        ARI = (1 - 1/3) / (1.5 - 1/3) = 4/7.
        Ten sam podział z innymi numerami klastrów daje ARI = 1.
        """
        self.assertAlmostEqual(adjusted_rand_index([0, 0, 1, 1], [0, 0, 1, 2]), 4 / 7)
        self.assertAlmostEqual(adjusted_rand_index([0, 0, 1, 1], [1, 1, 0, 0]), 1.0)

    def test_ari_matches_sklearn(self):
        """Na losowych etykietach wynik jest równy sklearn.metrics.adjusted_rand_score."""
        rng = np.random.default_rng(0)
        a, b = rng.integers(0, 4, 100), rng.integers(0, 5, 100)
        self.assertAlmostEqual(adjusted_rand_index(a, b), skm.adjusted_rand_score(a, b))

    def test_purity_hand_example(self):
        """Klaster 0 = {A, A, B} daje 2 trafienia, klaster 1 = {B} daje 1; razem 3 z 4."""
        self.assertEqual(purity(["A", "A", "B", "B"], [0, 0, 0, 1]), 0.75)

    def test_silhouette_matches_sklearn(self):
        """Na losowych danych wynik jest równy sklearn.metrics.silhouette_score."""
        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 3))
        labels = rng.integers(0, 3, 60)
        self.assertAlmostEqual(silhouette_score(X, labels), skm.silhouette_score(X, labels))


if __name__ == "__main__":
    unittest.main()
