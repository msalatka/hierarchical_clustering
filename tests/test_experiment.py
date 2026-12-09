"""
Testy wczytywania danych (datasets.py) i klasy Experiment (experiment.py).

Test MNIST jest pomijany, dopóki pliki nie zostaną pobrane
(dzieje się to automatycznie przy pierwszym uruchomieniu run_all.py).
"""

import os
import unittest

from datasets import DATA_DIR, MNIST_FILES, load_dataset
from experiment import Experiment

MNIST_AVAILABLE = all(os.path.exists(os.path.join(DATA_DIR, f)) for f in MNIST_FILES.values())


class TestExperiment(unittest.TestCase):

    def test_iris_dataset(self):
        """Iris ma 150 próbek po 4 cechy; ten sam seed daje tę samą próbkę."""
        X, y = load_dataset("iris")
        self.assertEqual((X.shape, len(y)), ((150, 4), 150))
        X1, _ = load_dataset("iris", n_samples=40, seed=1)
        X2, _ = load_dataset("iris", n_samples=40, seed=1)
        self.assertTrue((X1 == X2).all())

    def test_experiment_on_iris(self):
        """Domyślnie k = liczba klas (3); klastry są identyczne jak w sklearn."""
        r = Experiment(dataset="iris", linkage="average").run()
        self.assertEqual(r["n_clusters"], 3)
        self.assertAlmostEqual(r["agreement"], 1.0)
        self.assertAlmostEqual(r["ari"], r["ari_sklearn"])

    @unittest.skipUnless(MNIST_AVAILABLE, "MNIST not downloaded yet (run run_all.py once)")
    def test_experiment_on_mnist(self):
        """MNIST: 784 cechy, piksele 0–1, 10 klastrów, zgodność ze sklearn."""
        X, _ = load_dataset("mnist", n_samples=200)
        self.assertEqual(X.shape, (200, 784))
        self.assertTrue(0.0 <= X.min() and X.max() <= 1.0)
        r = Experiment(dataset="mnist", linkage="ward", n_samples=150).run()
        self.assertEqual(r["n_clusters"], 10)
        self.assertAlmostEqual(r["agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
