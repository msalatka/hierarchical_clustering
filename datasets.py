"""
Wczytywanie zbiorów danych.

Każda funkcja zwraca parę (X, y):
    X – macierz cech o kształcie (n, liczba cech), typ float,
    y – prawdziwe etykiety; służą do oceny wyników, algorytm klastrowania ich nie widzi.
"""

import gzip
import os
import urllib.request

import numpy as np
from sklearn.datasets import load_iris

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Oryginalne pliki MNIST (te same dane, które udostępnia sklearn.fetch_openml).
MNIST_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def subsample(X, y, n_samples, seed):
    """
    Losuje n_samples wierszy bez powtórzeń.
    """
    if n_samples is None or n_samples >= len(X):
        return X, y
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=n_samples, replace=False))
    return X[idx], y[idx]


def load_iris_data(n_samples=None, seed=0):
    X, y = load_iris(return_X_y=True)
    return subsample(X.astype(float), y, n_samples, seed)


def _download_mnist():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in MNIST_FILES.values():
        path = os.path.join(DATA_DIR, name)
        if not os.path.exists(path):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(MNIST_URL + name, path)


def _read_images(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 784)


def _read_labels(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def load_mnist_data(n_samples=1000, seed=0):
    """
    MNIST: odręcznie pisane cyfry 28 x 28 px (784 cechy), 10 klas, 70 000 obrazków.

    Algorytm ma złożoność O(n^3), dlatego losujemy próbkę n_samples obrazków.
    Piksele są skalowane do zakresu 0–1.
    """
    _download_mnist()
    X = np.vstack([_read_images(MNIST_FILES["train_images"]),
                   _read_images(MNIST_FILES["test_images"])])
    y = np.concatenate([_read_labels(MNIST_FILES["train_labels"]),
                        _read_labels(MNIST_FILES["test_labels"])])
    X = X.astype(float) / 255.0
    return subsample(X, y.astype(int), n_samples, seed)


DATASETS = {
    "iris": load_iris_data,
    "mnist": load_mnist_data,
}


def load_dataset(name, n_samples=None, seed=0):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASETS)}")
    if name == "mnist" and n_samples is None:
        n_samples = 1000
    return DATASETS[name](n_samples=n_samples, seed=seed)
