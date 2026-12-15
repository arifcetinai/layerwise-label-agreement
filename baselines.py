"""WANN and SimiFeat with their official code, on our final-layer CLS features, for all runs.

    python baselines.py <clone of wann-noisy-labels> <clone of SimiFeat>

Clones: github.com/francescodisalvo05/wann-noisy-labels (commit 8797ea0), github.com/UCSC-REAL/SimiFeat (commit 534af48).
Appends to results/baseline_runs.csv; finished runs are skipped.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

from data import CACHE_DIR, RUNS, load_run
from methods import low_fpr, metrics

sys.path.insert(0, os.path.abspath(sys.argv[2]))
sys.path.insert(0, os.path.abspath(sys.argv[1]))
import hoc                              # official SimiFeat
import src.model.WANN as wann           # official WANN


class TorchNearestNeighbors:
    """Exact Euclidean k-NN that replaces sklearn's NearestNeighbors inside WANN (sklearn crashed in our environment)."""
    def __init__(self, n_neighbors=5):
        self.k = n_neighbors

    def fit(self, X):
        self.X = torch.tensor(np.asarray(X), dtype=torch.float32, device="cuda")
        return self

    def kneighbors(self, Q):
        Q = torch.tensor(np.asarray(Q), dtype=torch.float32, device="cuda")
        distances, indices = [], []
        for s in range(0, len(Q), 2048):
            d, i = torch.cdist(Q[s:s + 2048], self.X).topk(self.k, dim=1, largest=False, sorted=True)
            distances.append(d.cpu())
            indices.append(i.cpu())
        return torch.cat(distances).numpy(), torch.cat(indices).numpy()


class ChunkedCosDistance:
    """Stands in for SimiFeat's N x N cosine distance matrix when it does not fit in memory (N > 30,000).
    SimiFeat only takes its top-k, which is computed here exactly, in chunks, on the GPU."""
    def __init__(self, features):
        self.f = torch.nn.functional.normalize(features.float().cuda(), dim=1)

    def topk(self, k, dim=1, largest=False, sorted=True):
        values, indices = [], []
        for s in range(0, len(self.f), 2048):
            v, i = (1.0 - self.f[s:s + 2048] @ self.f.T).topk(k, dim=1, largest=False, sorted=True)
            values.append(v.cpu())
            indices.append(i.cpu())
        return torch.cat(values), torch.cat(indices)


class SimiFeatArgs:
    min_similarity = 0.0
    num_classes = None


wann.NearestNeighbors = TorchNearestNeighbors
full_distance = hoc.cosDistance
path = "results/baseline_runs.csv"
done = set(pd.read_csv(path).run) if os.path.exists(path) else set()
for _, cfg in RUNS.iterrows():
    if cfg.run in done:
        continue
    y, clean, noisy, graphs, C = load_run(cfg.run)
    feat = np.load(f"{CACHE_DIR}/features/{cfg.backbone}_{cfg.features}_cls.npy", mmap_mode="r")[-1].astype(np.float32)

    # WANN: adaptive k on standardised features; the score is the selected k (a tiny fixed jitter breaks ties)
    X_std = (feat - feat.mean(0)) / (feat.std(0) + 1e-12)
    k_star = wann.WANN(kmin=11, kmax=51).find_k(X_std, y, kmin=11, kmax=51).astype(float)
    k_star += 1e-6 * np.random.default_rng(0).random(len(y))

    # SimiFeat: votes of the 10 nearest neighbours, cross-entropy score (exact top-k in chunks for N > 30,000)
    hoc.cosDistance = full_distance if len(y) <= 30000 else ChunkedCosDistance
    SimiFeatArgs.num_classes = C
    counts = hoc.count_knn_distribution(SimiFeatArgs(), torch.from_numpy(feat), torch.from_numpy(y), len(y), k=10, norm="l2")
    simifeat = hoc.get_score(counts, torch.from_numpy(y), k=10, method="ce").cpu().numpy()

    rows = [{"run": cfg.run, "method": name, **metrics(noisy, score), **low_fpr(noisy, score)}
            for name, score in [("WANN", k_star), ("SimiFeat", simifeat)]]
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print(cfg.run, "WANN", round(rows[0]["auroc"], 4), "SimiFeat", round(rows[1]["auroc"], 4), flush=True)
