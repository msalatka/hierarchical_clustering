"""
Uruchamia komplet eksperymentów do sprawozdania:

    1. Iris  – wszystkie metody łączenia,
    2. MNIST – wszystkie metody łączenia (próbka 1000 obrazków),
    3. czas działania w funkcji liczby próbek (MNIST, ward).

Wyniki: results/results.csv, results/time.csv oraz wykresy do prezentacji
(dla metody Warda). Parametry eksperymentów są w sekcji PARAMETRY poniżej.

    python run_all.py
"""

import csv
import os

from experiment import Experiment
from hierarchical_clustering import LINKAGES
from plots import plot_clusters, plot_dendrogram, plot_mnist_clusters

# ---------------- PARAMETRY ----------------
EXPERIMENTS = (
    [Experiment(dataset="iris", linkage=m) for m in LINKAGES]
    + [Experiment(dataset="mnist", linkage=m, n_samples=1000) for m in LINKAGES]
)
TIME_SIZES = [250, 500, 750, 1000, 1500]
# -------------------------------------------


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


os.makedirs("results", exist_ok=True)

# 1–2. Jakość klastrowania na Iris i MNIST
rows = []
for exp in EXPERIMENTS:
    print(f"Running {exp} ...")
    rows.append(exp.run())
    print(exp.summary(), "\n")
    if exp.linkage == "ward":  # wykresy do prezentacji
        if exp.dataset == "iris":
            plot_dendrogram(exp, "results/iris_ward_dendrogram.png")
            plot_clusters(exp, "results/iris_ward_clusters.png")
        else:
            plot_mnist_clusters(exp, "results/mnist_ward_digits.png")
save_csv(rows, "results/results.csv")

# 3. Czas działania
print("Timing (MNIST, ward):")
times = []
for n in TIME_SIZES:
    r = Experiment(dataset="mnist", linkage="ward", n_samples=n).run()
    times.append({"n_samples": n, "time_ours": r["time_ours"], "time_sklearn": r["time_sklearn"]})
    print(f"  n={n:>5}: ours {r['time_ours']:7.2f} s | sklearn {r['time_sklearn']:.3f} s")
save_csv(times, "results/time.csv")

# Podsumowanie
print("\nSummary:")
print(f"{'dataset':<8}{'linkage':<10}{'ARI':>7}{'purity':>8}{'silh.':>7}{'=sklearn':>10}")
for r in rows:
    print(f"{r['dataset']:<8}{r['linkage']:<10}{r['ari']:>7.3f}{r['purity']:>8.3f}"
          f"{r['silhouette']:>7.3f}{r['agreement']:>10.3f}")
print("\nResults saved to results/")
