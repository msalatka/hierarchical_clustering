import matplotlib

matplotlib.use("Agg")  # zapis do plików bez otwierania okien
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
          "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]  # paleta tab10


def majority_class(labels, y, c):
    classes, counts = np.unique(y[labels == c], return_counts=True)
    return classes[np.argmax(counts)]


def plot_dendrogram(exp, path):
    Z, k = exp.Z, exp.results["n_clusters"]
    cut = (Z[-k, 2] + Z[-(k - 1), 2]) / 2

    # kolejność klastrów od lewej do prawej w dendrogramie -> ich kolory
    leaves = dendrogram(Z, no_plot=True)["leaves"]
    order = []
    for p in leaves:
        if exp.labels[p] not in order:
            order.append(exp.labels[p])
    set_link_color_palette([COLORS[majority_class(exp.labels, exp.y, c) % 10] for c in order])

    many = len(exp.X) > 200  # przy dużych zbiorach pokazujemy tylko górne gałęzie
    opts = dict(truncate_mode="lastp", p=30) if many else dict(no_labels=True)
    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    dendrogram(Z, ax=ax, color_threshold=cut, above_threshold_color="black", **opts)
    ax.axhline(cut, color="black", linestyle="--", linewidth=1.2)
    ax.text(ax.get_xlim()[1] * 0.99, cut + ax.get_ylim()[1] * 0.015, f"cięcie: k = {k}",
            ha="right", va="bottom", fontsize=14)
    ax.set_ylabel("odległość łączenia", fontsize=14)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    set_link_color_palette(None)  # przywrócenie domyślnej palety SciPy


def plot_clusters(exp, path):
    Xc = exp.X - exp.X.mean(axis=0)                    # PCA przez SVD – tylko do rysowania
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T

    ours = np.array([majority_class(exp.labels, exp.y, c) for c in exp.labels])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, labels, title in zip(axes, (exp.y, ours), ("True classes", "Our clusters")):
        ax.scatter(P[:, 0], P[:, 1], c=labels, cmap="tab10", vmin=0, vmax=9, s=12)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_mnist_clusters(exp, path, per_cluster=10):
    k = exp.results["n_clusters"]
    fig, axes = plt.subplots(k, per_cluster, figsize=(per_cluster * 0.9, k * 0.95))
    for c in range(k):
        idx = np.flatnonzero(exp.labels == c)[:per_cluster]
        for j in range(per_cluster):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(idx):
                ax.imshow(exp.X[idx[j]].reshape(28, 28), cmap="gray_r")
        axes[c, 0].set_title(f"cluster {c} ({np.sum(exp.labels == c)})", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
