"""
Metryki oceny klastrowania

Metryki zewnętrzne – porównują klastry z prawdziwymi etykietami:
    adjusted_rand_index  zgodność podziałów z poprawką na przypadek (1 = idealnie, ~0 = losowo)
    purity               udział punktów należących do dominującej klasy swojego klastra (0..1)

Metryka wewnętrzna – nie korzysta z prawdziwych etykiet:
    silhouette_score     czy punkty są bliżej swojego klastra niż sąsiedniego (-1..1)
"""

import numpy as np


def pairs(x):
    """Liczba par, które można utworzyć z x elementów: x(x - 1) / 2."""
    return x * (x - 1) / 2


def contingency_table(labels_true, labels_pred):
    """Tablica kontyngencji: table[c, k] = liczba punktów klasy c w klastrze k."""
    classes = sorted(set(labels_true))
    clusters = sorted(set(labels_pred))
    table = np.zeros((len(classes), len(clusters)))
    for t, p in zip(labels_true, labels_pred):
        table[classes.index(t), clusters.index(p)] += 1
    return table


def adjusted_rand_index(labels_true, labels_pred):

    table = contingency_table(list(labels_true), list(labels_pred))
    n = table.sum()

    sum_cells = sum(pairs(v) for v in table.flatten())   # pary razem w obu podziałach
    sum_rows = sum(pairs(v) for v in table.sum(axis=1))  # pary razem w podziale prawdziwym
    sum_cols = sum(pairs(v) for v in table.sum(axis=0))  # pary razem w podziale przewidzianym

    expected = sum_rows * sum_cols / pairs(n)
    maximum = (sum_rows + sum_cols) / 2
    if maximum == expected:  # oba podziały trywialne (np. jeden klaster)
        return 1.0
    return (sum_cells - expected) / (maximum - expected)


def purity(labels_true, labels_pred):
    table = contingency_table(list(labels_true), list(labels_pred))
    return table.max(axis=0).sum() / table.sum()


def silhouette_score(X, labels):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    clusters = np.unique(labels)
    # macierz odległości euklidesowych, liczona wierszami
    D = np.array([np.sqrt(np.sum((X - X[i]) ** 2, axis=1)) for i in range(len(X))])

    scores = []
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            scores.append(0.0)
            continue
        a = D[i, own].sum() / (own.sum() - 1)    # -1, bo pomijamy sam punkt i
        b = min(D[i, labels == c].mean() for c in clusters if c != labels[i])
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))
