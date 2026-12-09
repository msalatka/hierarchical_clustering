"""
Testy klasy HierarchicalClustering.

Przykład ręczny: cztery punkty na prostej 0, 1, 3, 7 – wszystkie odległości
i łączenia można policzyć na kartce, więc oczekiwane wartości są wpisane wprost.
Na końcu cały algorytm jest porównywany ze SciPy i scikit-learn na zbiorze Iris.
"""

import unittest

import numpy as np
from scipy.cluster import hierarchy as sch
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score

from hierarchical_clustering import LINKAGES, HierarchicalClustering as HC

POINTS = np.array([[0.0], [1.0], [3.0], [7.0]])

# Macierz łączeń dla POINTS i metody single, policzona ręcznie:
#   krok 0: punkty 0 i 1 (odl. 1)          -> klaster 4 = {0, 1}
#   krok 1: punkt 2 i klaster 4 (odl. 2)   -> klaster 5 = {0, 1, 3}
#   krok 2: punkt 3 i klaster 5 (odl. 4)   -> klaster 6 = wszystkie
SINGLE_Z = [[0, 1, 1, 2], [2, 4, 2, 3], [3, 5, 4, 4]]


class TestSteps(unittest.TestCase):
    """Poszczególne kroki algorytmu na przykładzie ręcznym."""

    def test_distance(self):
        """Trójkąt 3-4-5: odległość (0, 0) od (3, 4) wynosi 5."""
        self.assertAlmostEqual(HC.distance(np.array([0, 0]), np.array([3, 4])), 5.0)

    def test_pairwise_distances(self):
        """Dla punktów na prostej odległość to |różnica|; macierz jest symetryczna z zerami na przekątnej."""
        expected = [[0, 1, 3, 7], [1, 0, 2, 6], [3, 2, 0, 4], [7, 6, 4, 0]]
        np.testing.assert_allclose(HC().pairwise_distances(POINTS), expected)

    def test_lance_williams(self):
        """
        Połączono punkty 0 i 1 (d_ij = 1); punkt 3 był w odległości 3 od punktu 0 i 2 od punktu 1.
        Odległość punktu 3 od nowego klastra {0, 1} dla każdej metody.
        """
        expected = {"single": 2, "complete": 3, "average": 2.5, "ward": np.sqrt(25 / 3)}
        for linkage, value in expected.items():
            self.assertAlmostEqual(HC(linkage=linkage).lance_williams(3, 2, 1, 1, 1, 1),
                                   value, msg=linkage)

    def test_find_closest_pair(self):
        """Najbliżej są punkty 0 i 1; bez punktu 0 wśród aktywnych – punkty 1 i 2."""
        D = HC().pairwise_distances(POINTS)
        self.assertEqual(HC.find_closest_pair(D, [0, 1, 2, 3])[:2], (0, 1))
        self.assertEqual(HC.find_closest_pair(D, [1, 2, 3])[:2], (1, 2))

    def test_linkage_matrix_single(self):
        """Cała macierz Z dla metody single (rozpisana na górze pliku)."""
        np.testing.assert_allclose(HC(linkage="single").linkage_matrix(POINTS), SINGLE_Z)

    def test_linkage_matrix_complete_and_average(self):
        """
        Wysokości łączeń: complete – 1, max(3, 2) = 3, max(7, 6, 4) = 7;
        average – 1, (3 + 2)/2 = 2.5, (7 + 6 + 4)/3.
        """
        np.testing.assert_allclose(HC(linkage="complete").linkage_matrix(POINTS)[:, 2], [1, 3, 7])
        np.testing.assert_allclose(HC(linkage="average").linkage_matrix(POINTS)[:, 2],
                                   [1, 2.5, 17 / 3])

    def test_cut_tree(self):
        """2 klastry: {0, 1, 3} i {7}; 3 klastry: {0, 1}, {3}, {7}."""
        Z = np.array(SINGLE_Z)
        np.testing.assert_array_equal(HC.cut_tree(Z, 4, 2), [0, 0, 0, 1])
        np.testing.assert_array_equal(HC.cut_tree(Z, 4, 3), [0, 0, 1, 2])

    def test_fit(self):
        """fit() zapisuje macierz łączeń i etykiety; fit_predict() zwraca etykiety."""
        model = HC(n_clusters=2, linkage="single").fit(POINTS)
        np.testing.assert_allclose(model.linkage_, SINGLE_Z)
        np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1])
        np.testing.assert_array_equal(HC(2, "single").fit_predict(POINTS), [0, 0, 0, 1])


class TestAgainstLibraries(unittest.TestCase):
    """Porównanie całego algorytmu z bibliotekami na zbiorze Iris."""

    @classmethod
    def setUpClass(cls):
        cls.X, _ = load_iris(return_X_y=True)

    def test_merge_heights_match_scipy(self):
        """Wysokości wszystkich 149 łączeń są równe wynikom scipy.cluster.hierarchy.linkage."""
        for m in LINKAGES:
            np.testing.assert_allclose(HC(linkage=m).linkage_matrix(self.X)[:, 2],
                                       sch.linkage(self.X, m)[:, 2], atol=1e-9, err_msg=m)

    def test_labels_match_sklearn(self):
        """
        Podział na 3 klastry jest identyczny jak w sklearn.AgglomerativeClustering.
        Porównujemy przez ARI (= 1), bo numeracja klastrów może się różnić.
        """
        for m in LINKAGES:
            ours = HC(3, m).fit_predict(self.X)
            lib = AgglomerativeClustering(n_clusters=3, linkage=m).fit_predict(self.X)
            self.assertAlmostEqual(adjusted_rand_score(ours, lib), 1.0, msg=m)


if __name__ == "__main__":
    unittest.main()
