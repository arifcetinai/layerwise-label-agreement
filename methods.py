"""Label agreement, label-flip injection and the detectors. Only the given labels y are used here,
except in metrics() and oracle_weights(), which use the true noise mask."""
import numpy as np
from scipy.stats import rankdata
from sklearn.covariance import ledoit_wolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAYERS = [f"cls{l}" for l in range(12)] + [f"avg{l}" for l in range(12)]   # CLS and mean patch token, blocks 1-12
FINAL_KS = [10, 25, 50, 100, 250]                                          # final embedding, 5 values of k
DEEP = list(range(6, 12)) + list(range(18, 24))                            # blocks 7-12
RATE = 0.10                                                                # share of labels changed by an injection


def agreement_bank(y, graphs, k=10):
    """29 columns: share of each example's neighbours that carry its label."""
    columns = []
    for name in LAYERS:
        columns.append((y[graphs[name][:, :k]] == y[:, None]).mean(1))
    for kf in FINAL_KS:
        columns.append((y[graphs["final250"][:, :kf]] == y[:, None]).mean(1))
    return np.stack(columns, 1)


def fixed_detectors():
    """Weights over the 29 error columns for the seven detectors that need no fitting."""
    weights = {}
    for i, k in enumerate(FINAL_KS):
        weights[f"final_k{k}"] = np.eye(29)[24 + i]
    weights["profile"] = np.zeros(29)
    weights["profile"][:24] = 1 / 24
    weights["profile_deep"] = np.zeros(29)
    weights["profile_deep"][DEEP] = 1 / len(DEEP)
    return weights


# ---------------------------------------------------------------- label-flip injection

def inject_symmetric(y, C, rng):
    """Original method: about 10% of labels move to a random other class."""
    flip = rng.random(len(y)) < RATE
    y_new = y.copy()
    y_new[flip] = (y[flip] + rng.integers(1, C, flip.sum())) % C
    return y_new, flip.astype(int)


def target_probabilities(y, graphs, C):
    """P[c, c'] ~ (T[c, c'] + eps) / (p[c'] + eps): T = confusion of the given labels among final-layer 10-NN
    neighbours, p = class frequencies. Confusable classes are preferred, frequent classes are not."""
    T = np.zeros((C, C))
    np.add.at(T, (np.repeat(y, 10), y[graphs["final250"][:, :10]].ravel()), 1.0)
    np.fill_diagonal(T, 0)
    T = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    p = np.bincount(y, minlength=C) / len(y)
    P = (T + 1e-3) / (p[None, :] + 1e-3)
    np.fill_diagonal(P, 0)
    return P / P.sum(1, keepdims=True)


def sample_new_labels(P, old_labels, rng):
    cdf = P[old_labels].cumsum(1)
    cdf /= cdf[:, -1:]
    u = rng.random(len(old_labels))
    return np.minimum((u[:, None] > cdf).sum(1), P.shape[1] - 1)


def inject_cc1(y, graphs, C, rng):
    """Class-conditional injection: about 10% of labels, new class drawn from target_probabilities."""
    P = target_probabilities(y, graphs, C)
    idx = np.where(rng.random(len(y)) < RATE)[0]
    y_new = y.copy()
    y_new[idx] = sample_new_labels(P, y[idx], rng)
    return y_new, (y_new != y).astype(int)


def reference_votes(y, graphs, C):
    """Label shares among 20 reference neighbours, taken from the other half of a fixed random split."""
    N = len(y)
    fold = np.random.default_rng([777, 0]).integers(0, 2, N)
    nb = graphs["final250"]
    order = np.argsort(fold[nb] == fold[:, None], axis=1, kind="stable")[:, :20]
    reference = np.take_along_axis(nb, order, 1)
    votes = np.zeros((N, C), np.float32)
    np.add.at(votes, (np.repeat(np.arange(N), 20), y[reference].ravel()), 1.0)
    return votes / 20


def inject_confident(y, graphs, C, rng, only_confident=True, hard=False):
    """conf: change only labels that agree with >= half of their reference neighbours. hard: the new label is the
    most common other label among the reference neighbours (operators conf, conf_hard and hard)."""
    N = len(y)
    P = target_probabilities(y, graphs, C)
    votes = reference_votes(y, graphs, C)
    confidence = votes[np.arange(N), y]
    votes[np.arange(N), y] = -1
    sources = np.where(confidence >= 0.5)[0] if only_confident else np.arange(N)
    idx = sources[rng.random(len(sources)) < min(1.0, RATE * N / len(sources))]
    new = sample_new_labels(P, y[idx], rng)
    if hard:
        new = np.where(votes[idx].max(1) > 0, votes[idx].argmax(1), new)
    rng.integers(1, C, len(idx))          # unused draw; keeps the random sequence of the saved results
    y_new = y.copy()
    y_new[idx] = new
    return y_new, (y_new != y).astype(int)


def inject(y, graphs, C, operator, rng):
    if operator == "cc1":
        return inject_cc1(y, graphs, C, rng)
    if operator == "conf":
        return inject_confident(y, graphs, C, rng)
    if operator == "conf_hard":
        return inject_confident(y, graphs, C, rng, hard=True)
    return inject_confident(y, graphs, C, rng, only_confident=False, hard=True)    # "hard"


# ---------------------------------------------------------------- detectors fitted on injected flips

def fit_logistic(X, t):
    """Standardised inputs; loss = mean log-loss + 1e-3 * |w|^2 (C = 1 / (2e-3 N))."""
    model = LogisticRegression(C=1 / (2e-3 * len(t)), solver="newton-cg", max_iter=1000)
    return make_pipeline(StandardScaler(), model).fit(X, t)


def column_aurocs(t, S):
    """AUROC of every column of S (rank formula)."""
    R = np.apply_along_axis(rankdata, 0, S)
    n1 = t.sum()
    n0 = len(t) - n1
    return (R[t == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def top5_weights(S, t):
    """Uniform weights on the 5 columns that best recover the injected flips."""
    w = np.zeros(S.shape[1])
    w[np.argsort(-column_aurocs(t, S))[:5]] = 1 / 5
    return w


def moments(S, t):
    """Separation delta and pooled within-group covariance Sigma of the error columns S."""
    flipped, kept = S[t == 1], S[t == 0]
    delta = flipped.mean(0) - kept.mean(0)
    Z = np.concatenate([flipped - flipped.mean(0), kept - kept.mean(0)])
    Sigma = Z.T @ Z / (len(Z) - 2)
    return delta, Sigma


def solve_weights(delta, Sigma):
    """Maximise w.delta / sqrt(w'Sigma w) over w >= 0, sum(w) = 1. The ratio is scale-invariant, so we solve the QP
    min 0.5 v'Sigma v - delta.v with v >= 0 by exact cyclic coordinate descent and normalise v."""
    R = len(delta)
    if (delta <= 0).all():
        return np.full(R, 1.0 / R)                  # no column separates the groups: uniform fallback
    scale = 1.0 / np.sqrt(np.diag(Sigma).mean())
    A, b = Sigma * scale ** 2, delta * scale
    diag = np.diag(A).copy()
    v = np.maximum(b, 0) / diag
    v *= max(v @ b, 1e-12) / max(v @ A @ v, 1e-12)
    grad = A @ v - b
    for _ in range(5000):
        largest_step = 0.0
        for j in range(R):
            new = max(0.0, v[j] - grad[j] / diag[j])
            step = new - v[j]
            if step != 0.0:
                grad += step * A[:, j]
                v[j] = new
                largest_step = max(largest_step, abs(step))
        if largest_step < 1e-12:
            break
    return v / v.sum() if v.sum() > 0 else np.full(R, 1.0 / R)


def covariance_weights(S, t):
    """The proposed weighting."""
    delta, Sigma = moments(S, t)
    return solve_weights(delta, Sigma)


def oracle_weights(S, noisy):
    """ORACLE*: covariance weights from the true noise mask, 2-fold, out-of-fold scores."""
    fold = np.random.default_rng([99, 0]).integers(0, 2, len(noisy))
    scores = np.zeros(len(noisy))
    for f in (0, 1):
        train = fold != f
        scores[~train] = S[~train] @ covariance_weights(S[train], noisy[train])
    return scores


def metrics(noisy, score):
    """AUROC, average precision, and precision / recall among the 5% highest scores."""
    top = np.argsort(-score, kind="stable")[:max(1, int(round(0.05 * len(score))))]
    hits = noisy[top].sum()
    return {"auroc": roc_auc_score(noisy, score), "ap": average_precision_score(noisy, score),
            "p5": hits / len(top), "r5": hits / max(1, noisy.sum())}


def low_fpr(noisy, score):
    """TPR at 1% and 5% FPR, read from the ROC curve with linear interpolation between its vertices (the expected
    value when ties are broken at random), and the FPR among the 5% highest scores."""
    fpr, tpr, _ = roc_curve(noisy, score)
    top = np.argsort(-score, kind="stable")[:max(1, int(round(0.05 * len(score))))]
    return {"tpr_fpr1": np.interp(0.01, fpr, tpr), "tpr_fpr5": np.interp(0.05, fpr, tpr),
            "fpr5": (len(top) - noisy[top].sum()) / (len(noisy) - noisy.sum())}


# ---------------------------------------------------------------- original method (baseline)

def original_candidates(X, lr):
    scores = {}
    for i, k in enumerate(FINAL_KS):
        scores[f"final_k{k}"] = 1 - X[:, 24 + i]
    scores["profile"] = 1 - X[:, :24].mean(1)
    scores["profile_deep"] = 1 - X[:, DEEP].mean(1)
    scores["lr"] = lr.decision_function(X)
    return scores


def original_method(y, graphs, C, seed):
    """Fit LR on symmetric draw A, pick the candidate that best recovers the flips of draw B, score the given labels."""
    rng = np.random.default_rng(1000 + seed)
    y_a, t_a = inject_symmetric(y, C, rng)
    lr = fit_logistic(agreement_bank(y_a, graphs), t_a)
    y_b, t_b = inject_symmetric(y, C, rng)
    best, best_auroc = None, -1
    for name, score in original_candidates(agreement_bank(y_b, graphs), lr).items():
        if roc_auc_score(t_b, score) > best_auroc:
            best, best_auroc = name, roc_auc_score(t_b, score)
    return original_candidates(agreement_bank(y, graphs), lr)[best]


# ---------------------------------------------------------------- secondary weightings
# Not methods of the paper. uniform, sep and diag are the ablation of Table 3; together with the others they complete
# the 17-candidate pool ranked in the injection-validation analysis (Table 4).

def ablation_weightings(S, t):
    """Simpler linear weightings: uniform, separation only, separation over variance."""
    delta, Sigma = moments(S, t)
    uniform = np.full(29, 1 / 29)
    sep = np.maximum(delta, 0)
    diag = np.maximum(delta, 0) / np.diag(Sigma)
    weights = {}
    weights["uniform"] = uniform
    weights["sep"] = sep / sep.sum() if sep.sum() > 0 else uniform
    weights["diag"] = diag / diag.sum() if diag.sum() > 0 else uniform
    return weights


def other_candidates(S, t, keep):
    """Ledoit-Wolf covariance, 50% diagonal shrinkage, greedy subset, covariance weights on a trimmed sample."""
    delta, Sigma = moments(S, t)
    sd = np.sqrt(np.diag(Sigma))
    flipped, kept = S[t == 1], S[t == 0]
    Z = np.concatenate([flipped - flipped.mean(0), kept - kept.mean(0)])
    lw_corr = ledoit_wolf(Z / sd)[0]
    weights = {}
    weights["lw"] = solve_weights(delta, lw_corr * np.outer(sd, sd))
    weights["shrink05"] = solve_weights(delta, 0.5 * Sigma + 0.5 * np.diag(np.diag(Sigma)))
    weights["greedy"] = greedy_subset(delta, Sigma)
    weights["full_trim"] = covariance_weights(S[keep], t[keep])
    return weights


def ratio(w, delta, Sigma):
    return w @ delta / np.sqrt(max(w @ Sigma @ w, 1e-18))


def greedy_subset(delta, Sigma):
    """Uniform weights on a greedily grown subset of up to 12 columns."""
    chosen = [int(np.argmax(delta / np.sqrt(np.diag(Sigma))))]
    best = ratio(np.eye(29)[chosen[0]], delta, Sigma)
    while len(chosen) < 12:
        best_j, best_value = None, -np.inf
        for j in range(29):
            if j not in chosen:
                value = ratio(np.bincount(chosen + [j], minlength=29) / (len(chosen) + 1), delta, Sigma)
                if value >= best_value:          # on ties, take the last column
                    best_j, best_value = j, value
        if best_value <= best + 1e-4:
            break
        best = best_value
        chosen.append(best_j)
    w = np.zeros(29)
    w[chosen] = 1 / len(chosen)
    return w


def candidate_pool(S_a, t_a, trim):
    """The 16 linear candidates of the injection analysis, in the order used for the paper (LR is the 17th)."""
    pool = fixed_detectors()
    pool.update(ablation_weightings(S_a, t_a))
    pool["full"] = covariance_weights(S_a, t_a)
    pool.update(other_candidates(S_a, t_a, trim))
    pool["top5"] = top5_weights(S_a, t_a)
    return pool
