"""
Klasa Experiment – jeden eksperyment to jeden zestaw parametrów.

Zmiana zbioru, metody łączenia, liczby klastrów lub rozmiaru próbki
to zmiana jednego argumentu:

    Experiment(dataset="iris").run()
    Experiment(dataset="mnist", linkage="average", n_samples=2000).run()
"""

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from datasets import load_dataset
from hierarchical_clustering import HierarchicalClustering
from metrics import adjusted_rand_index, purity, silhouette_score


@dataclass
class Experiment:
    """
    Parametry
    ---------
    dataset : {"iris", "mnist"}
    linkage : {"single", "complete", "average", "ward"}
    n_clusters : int lub None
        None oznacza liczbę prawdziwych klas w zbiorze.
    n_samples : int lub None
        Rozmiar próbki; None oznacza cały Iris lub 1000 obrazków MNIST.
    seed : int
        Ziarno losowania próbki.

    Po wywołaniu run() dostępne są: results (słownik metryk) oraz X, y,
    Z, labels, labels_lib (dane i wyniki potrzebne do wykresów).
    """

    dataset: str = "iris"
    linkage: str = "ward"
    n_clusters: int = None
    n_samples: int = None
    seed: int = 0
    results: dict = field(default_factory=dict, repr=False)

    def run(self):
        """Uruchamia własną implementację i scikit-learn, liczy metryki, zwraca słownik wyników."""
        X, y = load_dataset(self.dataset, self.n_samples, self.seed)
        k = self.n_clusters or len(np.unique(y))

        # własna implementacja
        model = HierarchicalClustering(n_clusters=k, linkage=self.linkage)
        start = time.perf_counter()
        model.fit(X)
        time_ours = time.perf_counter() - start

        # scikit-learn – punkt odniesienia
        start = time.perf_counter()
        labels_lib = AgglomerativeClustering(n_clusters=k,
                                             linkage=self.linkage).fit_predict(X)
        time_lib = time.perf_counter() - start

        self.X, self.y = X, y
        self.Z, self.labels, self.labels_lib = model.linkage_, model.labels_, labels_lib

        self.results = {
            "dataset": self.dataset,
            "linkage": self.linkage,
            "n_samples": len(X),
            "n_clusters": k,
            "ari": adjusted_rand_index(y, self.labels),
            "purity": purity(y, self.labels),
            "silhouette": silhouette_score(X, self.labels),
            "ari_sklearn": adjusted_rand_score(y, labels_lib),
            # ARI między naszymi klastrami a klastrami sklearn: 1.0 = ten sam podział
            "agreement": adjusted_rand_score(self.labels, labels_lib),
            "time_ours": time_ours,
            "time_sklearn": time_lib,
        }
        return self.results

    def summary(self):
        r = self.results
        return (f"[{r['dataset']} | {r['linkage']} | n={r['n_samples']} | k={r['n_clusters']}]\n"
                f"  ARI        : {r['ari']:.3f}   (sklearn: {r['ari_sklearn']:.3f})\n"
                f"  Purity     : {r['purity']:.3f}\n"
                f"  Silhouette : {r['silhouette']:.3f}\n"
                f"  Same clusters as sklearn (ARI ours vs sklearn): {r['agreement']:.3f}\n"
                f"  Time       : ours {r['time_ours']:.2f} s, sklearn {r['time_sklearn']:.3f} s")
