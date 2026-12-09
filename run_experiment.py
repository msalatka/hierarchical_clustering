"""
Uruchamia jeden eksperyment z parametrami podanymi w linii poleceń.
Wyniki wypisuje w konsoli, wykresy zapisuje w folderze results/.

Przykłady:
    python run_experiment.py
    python run_experiment.py --dataset mnist --linkage average --samples 1500
    python run_experiment.py --dataset iris --linkage single --k 2
"""

import argparse
import os

from experiment import Experiment
from hierarchical_clustering import LINKAGES
from plots import plot_clusters, plot_dendrogram, plot_mnist_clusters

parser = argparse.ArgumentParser(description="Run one hierarchical clustering experiment.")
parser.add_argument("--dataset", default="iris", choices=["iris", "mnist"])
parser.add_argument("--linkage", default="ward", choices=LINKAGES)
parser.add_argument("--k", type=int, default=None,
                    help="number of clusters (default: number of classes)")
parser.add_argument("--samples", type=int, default=None,
                    help="sample size (default: all Iris / 1000 MNIST)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

exp = Experiment(dataset=args.dataset, linkage=args.linkage,
                 n_clusters=args.k, n_samples=args.samples, seed=args.seed)
print(f"Running {exp} ...")
exp.run()
print(exp.summary())

os.makedirs("results", exist_ok=True)
name = f"results/{exp.dataset}_{exp.linkage}"
plot_dendrogram(exp, f"{name}_dendrogram.png")
plot_clusters(exp, f"{name}_clusters.png")
if exp.dataset == "mnist":
    plot_mnist_clusters(exp, f"{name}_digits.png")
print(f"Plots saved to {name}_*.png")
