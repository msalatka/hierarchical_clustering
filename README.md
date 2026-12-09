# Klastrowanie hierarchiczne – własna implementacja

Aglomeracyjne klastrowanie hierarchiczne napisane od zera (tylko NumPy),
przetestowane na zbiorach **Iris** i **MNIST** i porównane z `scikit-learn` / `SciPy`.

## Struktura

| Plik | Co zawiera |
|---|---|
| `hierarchical_clustering.py` | **algorytm**: cały w klasie `HierarchicalClustering` – `fit`, `fit_predict`, `labels_`, `linkage_` i metody `distance`, `pairwise_distances`, `lance_williams`, `find_closest_pair`, `linkage_matrix`, `cut_tree` |
| `datasets.py` | wczytywanie Iris i MNIST (+ losowanie próbki) |
| `metrics.py` | własne metryki: ARI, purity, silhouette |
| `experiment.py` | klasa `Experiment` – jeden eksperyment = jeden zestaw parametrów |
| `plots.py` | wykresy do prezentacji: dendrogram z cięciem na k klastrów, klastry w 2D, cyfry MNIST |
| `run_experiment.py` | **program 1**: jeden eksperyment z parametrami z linii poleceń |
| `run_all.py` | **program 2**: komplet eksperymentów do sprawozdania |
| `tests/` | testy jednostkowe (17) |

Biblioteki `scikit-learn` i `SciPy` są używane tylko do wczytania Iris,
porównania wyników i rysowania dendrogramu – nie w samym algorytmie.

## Uruchomienie

```bash
pip install -r requirements.txt

python run_all.py                 # wszystkie eksperymenty -> results/
python run_experiment.py          # Iris, ward
python run_experiment.py --dataset mnist --linkage average --samples 1500 --k 10
python -m unittest discover -v    # testy
```

Przy pierwszym użyciu MNIST pliki (~11 MB) pobierają się do folderu `data/`.

## Zmiana parametrów

```python
from experiment import Experiment

exp = Experiment(dataset="mnist", linkage="ward", n_clusters=10, n_samples=1000, seed=0)
exp.run()
print(exp.summary())
```

W `run_all.py` parametry wszystkich eksperymentów są w liście `EXPERIMENTS` na górze pliku.

## Metryki

- **ARI** (Adjusted Rand Index) – zgodność klastrów z prawdziwymi klasami; 1 = idealnie, ~0 = losowo.
- **Purity** – jaka część punktów należy do najczęstszej klasy swojego klastra.
- **Silhouette** – jakość klastrów bez prawdziwych etykiet; od −1 do 1.
- **Agreement** – ARI między naszymi klastrami a klastrami sklearn; 1 = identyczne.

## Wyniki

| zbiór | linkage | ARI | purity | silhouette | = sklearn |
|---|---|---|---|---|---|
| Iris | single | 0.564 | 0.680 | 0.512 | 1.000 |
| Iris | complete | 0.642 | 0.840 | 0.514 | 1.000 |
| Iris | average | **0.759** | **0.907** | 0.554 | 1.000 |
| Iris | ward | 0.731 | 0.893 | 0.554 | 1.000 |
| MNIST (1000) | single | 0.000 | 0.126 | 0.020 | 1.000 |
| MNIST (1000) | complete | 0.084 | 0.343 | 0.036 | 1.000 |
| MNIST (1000) | average | 0.038 | 0.272 | 0.049 | 1.000 |
| MNIST (1000) | ward | **0.404** | **0.616** | 0.038 | 1.000 |

Złożoność: O(n³) czasu, O(n²) pamięci. MNIST: 1000 obrazków ok. 3–4 s, 1500 ok. 7–9 s (czasy zależą od komputera i różnią się między uruchomieniami).
