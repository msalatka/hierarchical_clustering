"""
Algorytm:
    1. Każdy punkt jest osobnym klastrem.
    2. Liczymy macierz odległości euklidesowych między wszystkimi punktami.
    3. n - 1 razy łączymy dwa najbliższe klastry i wyznaczamy odległości
       nowego klastra do pozostałych wzorem Lance'a-Williamsa.
    4. Drzewo (macierz łączeń Z) przecinamy na zadaną liczbę klastrów.

"""

import numpy as np

LINKAGES = ["single", "complete", "average", "ward"]


class HierarchicalClustering:
    """
    Parametry:
    n_clusters : int
        Liczba klastrów, na którą tniemy drzewo.
    linkage : {"single", "complete", "average", "ward"}
        Metoda łączenia, czyli sposób liczenia odległości między klastrami.

    Atrybuty (po wywołaniu fit):
    linkage_ : ndarray, kształt (n - 1, 4)
        Macierz łączeń Z w formacie scipy.cluster.hierarchy.linkage.
    labels_ : ndarray, kształt (n,)
        Etykieta klastra (0 .. n_clusters - 1) dla każdego punktu.

    Przykład:
    >>> model = HierarchicalClustering(n_clusters=3, linkage="ward")
    >>> labels = model.fit_predict(X)
    """

    def __init__(self, n_clusters=2, linkage="ward"):
        if linkage not in LINKAGES:
            raise ValueError(f"Unknown linkage: {linkage}")
        self.n_clusters = n_clusters
        self.linkage = linkage

    def fit(self, X):
        """Buduje drzewo dla danych X (n punktów x cechy) i tnie je na n_clusters klastrów."""
        X = np.asarray(X, dtype=float)
        self.linkage_ = self.linkage_matrix(X)
        self.labels_ = self.cut_tree(self.linkage_, X.shape[0], self.n_clusters)
        return self

    def fit_predict(self, X):
        """Wywołuje fit(X) i zwraca etykiety klastrów."""
        return self.fit(X).labels_

    # ------------------------------------------------------------------ #
    # Krok 1: odległości między punktami
    # ------------------------------------------------------------------ #
    @staticmethod
    def distance(a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    def pairwise_distances(self, X):
        n = X.shape[0]
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = self.distance(X[i], X[j])
                D[j, i] = D[i, j]
        return D

    # ------------------------------------------------------------------ #
    # Krok 2: odległość nowego klastra (wzór Lance'a-Williamsa)
    # ------------------------------------------------------------------ #
    def lance_williams(self, d_ki, d_kj, d_ij, n_i, n_j, n_k):
        if self.linkage == "single":
            return min(d_ki, d_kj)
        if self.linkage == "complete":
            return max(d_ki, d_kj)
        if self.linkage == "average":
            return (n_i * d_ki + n_j * d_kj) / (n_i + n_j)
        # ward
        value = ((n_i + n_k) * d_ki ** 2
                 + (n_j + n_k) * d_kj ** 2
                 - n_k * d_ij ** 2) / (n_i + n_j + n_k)
        return np.sqrt(max(value, 0.0))  # max() chroni przed ujemnym błędem zaokrągleń

    # ------------------------------------------------------------------ #
    # Krok 3: budowa drzewa
    # ------------------------------------------------------------------ #
    @staticmethod
    def find_closest_pair(D, active):
        """
        Zwraca (a, b, odległość) dla dwóch najbliższych klastrów z listy active.
        """
        sub = D[np.ix_(active, active)]                       # odległości tylko między aktywnymi
        np.fill_diagonal(sub, np.inf)                         # wyklucza pary (klaster, ten sam klaster)
        x, y = np.unravel_index(np.argmin(sub), sub.shape)    # (wiersz, kolumna) minimum
        return active[x], active[y], sub[x, y]

    def linkage_matrix(self, X):
        """
        Wykonuje n - 1 łączeń i zwraca macierz łączeń Z.
        """
        X = np.asarray(X, dtype=float)
        n = X.shape[0]

        # Każdy klaster, który kiedykolwiek powstanie (n punktów + n - 1 nowych),
        # ma w D własny wiersz o numerze równym swojemu id.
        D = np.zeros((2 * n - 1, 2 * n - 1))
        D[:n, :n] = self.pairwise_distances(X)
        size = {i: 1 for i in range(n)}    # id klastra -> liczba punktów
        active = list(range(n))            # id klastrów, które jeszcze istnieją
        Z = np.zeros((n - 1, 4))

        for step in range(n - 1):
            # a) najbliższa para
            best_a, best_b, best_d = self.find_closest_pair(D, active)

            # b) nowy klaster
            a, b = min(best_a, best_b), max(best_a, best_b)
            new = n + step
            size[new] = size[a] + size[b]
            Z[step] = [a, b, best_d, size[new]]

            # c) odległości nowego klastra do pozostałych
            active.remove(a)
            active.remove(b)
            for k in active:
                D[k, new] = self.lance_williams(D[k, a], D[k, b], best_d,
                                                size[a], size[b], size[k])
                D[new, k] = D[k, new]
            active.append(new)

        return Z

    # ------------------------------------------------------------------ #
    # Krok 4: cięcie drzewa
    # ------------------------------------------------------------------ #
    @staticmethod
    def cut_tree(Z, n, n_clusters):
        """
        Zamienia macierz łączeń Z na etykiety klastrów.
        """
        members = {i: [i] for i in range(n)}    # id klastra -> lista punktów
        for t in range(n - n_clusters):
            a, b = int(Z[t, 0]), int(Z[t, 1])
            members[n + t] = members.pop(a) + members.pop(b)

        labels = np.zeros(n, dtype=int)
        for label, points in enumerate(sorted(members.values(), key=min)):
            for p in points:
                labels[p] = label
        return labels
