"""Uncertainty methods, calibration and metrics for classification.

All predictors return probs of shape (T, N, K): T stochastic samples, N images, K classes.
With p_mean = mean over T:
  total uncertainty     = H[p_mean]                    (predictive entropy)
  aleatoric             = mean_t H[p_t]                (expected entropy: noise in the data)
  epistemic             = total - aleatoric            (mutual information: model disagreement)
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .data import augment

EPS = 1e-12


# ---------- predictors ----------
@torch.no_grad()
def _batched(fn, x, bs=512):
    return torch.cat([fn(x[i:i + bs]) for i in range(0, len(x), bs)])


@torch.no_grad()
def logits_of(model, x):
    model.eval()
    return _batched(model, x)


def softmax_predict(model, x, T_temp=1.0):
    return torch.softmax(logits_of(model, x) / T_temp, -1)[None]


@torch.no_grad()
def mc_dropout_predict(model, x, T=20):
    """Keep dropout ON at test time: each pass samples a different thinned network."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    out = torch.stack([torch.softmax(_batched(model, x), -1) for _ in range(T)])
    model.eval()
    return out


@torch.no_grad()
def tta_predict(model, x, T=20, seed=0):
    """Same model, T randomly shifted / intensity-jittered copies of each input."""
    model.eval()
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.stack([torch.softmax(_batched(model, augment(x)), -1) for _ in range(T)])


def ensemble_predict(models, x):
    return torch.cat([softmax_predict(m, x) for m in models])


# ---------- temperature scaling ----------
def fit_temperature(model, x_val, y_val):
    """Find T > 0 minimising NLL of softmax(logits / T) on held-out data.
    T > 1 softens over-confident predictions; accuracy is unchanged (argmax is the same)."""
    logits = logits_of(model, x_val)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), y_val)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


# ---------- uncertainty measures ----------
def entropy(p, dim=-1):
    return -(p * (p + EPS).log()).sum(dim)


def decompose(probs):
    p_mean = probs.mean(0)
    total = entropy(p_mean)
    aleatoric = entropy(probs).mean(0)
    return p_mean, total, aleatoric, (total - aleatoric).clamp_min(0)


# ---------- metrics ----------
def ece(p, y, n_bins=15):
    """Expected calibration error: average |confidence - accuracy| over confidence bins."""
    conf, pred = p.max(-1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    e = torch.zeros(())
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.float().mean() * (conf[m].mean() - acc[m].mean()).abs()
    return e.item()


def nll(p, y):
    return -(p[torch.arange(len(y)), y] + EPS).log().mean().item()


def brier(p, y):
    return ((p - nn.functional.one_hot(y, p.shape[-1]).float()) ** 2).sum(-1).mean().item()


def error_auroc(u, p, y):
    """Can the uncertainty score tell wrong predictions from right ones? 0.5 = chance."""
    wrong = (p.argmax(-1) != y).numpy()
    if wrong.all() or not wrong.any():
        return float("nan")
    return float(roc_auc_score(wrong, u.numpy()))


def risk_coverage(u, p, y):
    """Sort by uncertainty; error rate when we only keep the most certain fraction."""
    order = u.argsort()
    wrong = (p.argmax(-1) != y).float()[order]
    cov = torch.arange(1, len(y) + 1) / len(y)
    risk = wrong.cumsum(0) / torch.arange(1, len(y) + 1)
    return cov.numpy(), risk.numpy()


def reliability(p, y, n_bins=15):
    conf, pred = p.max(-1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    mids, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        mids.append(((lo + hi) / 2).item())
        accs.append(acc[m].mean().item() if m.any() else np.nan)
        counts.append(m.sum().item())
    return np.array(mids), np.array(accs), np.array(counts)
