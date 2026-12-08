"""Evaluate accuracy, calibration and uncertainty, in-distribution and under shift.

  python evaluate.py                                  # uses runs/swin_seed0.pt
  python evaluate.py --ckpt runs/swin_seed0.pt runs/swin_seed1.pt runs/swin_seed2.pt
                                                      # 2+ checkpoints -> deep ensemble too

Test sets: axial (same distribution as training), coronal and sagittal (shifted views).
Outputs: a table in the terminal, results/metrics.csv, results/figures.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import uq  # noqa: E402
from src.data import load_split  # noqa: E402
from src.swin import SwinClassifier  # noqa: E402


def load(path):
    ck = torch.load(path, map_location="cpu")
    d = ck["dropout"]
    m = SwinClassifier(drop=d, attn_drop=d, head_drop=2 * d)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", default=["runs/swin_seed0.pt"])
    ap.add_argument("--T", type=int, default=10, help="samples for MC dropout and TTA")
    ap.add_argument("--max_test", type=int, default=2000, help="test images per set (full: ~8-18k; use 0 for all)")
    args = ap.parse_args()
    out = Path("results")
    out.mkdir(exist_ok=True)

    models = [load(p) for p in args.ckpt]
    model = models[0]

    # Temperature is fitted on the axial VALIDATION set, never on test data.
    xv, yv = load_split("axial", "val").tensors
    temp = uq.fit_temperature(model, xv, yv)
    print(f"fitted temperature T = {temp:.2f}  (>1 means the raw model was over-confident)\n")

    methods = {
        "softmax": lambda x: uq.softmax_predict(model, x),
        "temp_scaled": lambda x: uq.softmax_predict(model, x, temp),
        "mc_dropout": lambda x: uq.mc_dropout_predict(model, x, args.T),
        "tta": lambda x: uq.tta_predict(model, x, args.T),
    }
    if len(models) > 1:
        methods["ensemble"] = lambda x: uq.ensemble_predict(models, x)

    rows, store = [], {}
    for view in ["axial", "coronal", "sagittal"]:
        x, y = load_split(view, "test", max_n=args.max_test or None).tensors
        for name, fn in methods.items():
            probs = fn(x)
            p, total, alea, epi = uq.decompose(probs)
            rows.append({
                "test_set": view, "method": name,
                "accuracy": (p.argmax(-1) == y).float().mean().item(),
                "ece": uq.ece(p, y), "nll": uq.nll(p, y), "brier": uq.brier(p, y),
                "auroc_entropy": uq.error_auroc(total, p, y),
                "auroc_mutual_info": uq.error_auroc(epi, p, y) if probs.shape[0] > 1 else float("nan"),
                "mean_entropy": total.mean().item(),
                "mean_mutual_info": epi.mean().item(),
            })
            store[(view, name)] = (p, total, y)

    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"{'test set':<10}{'method':<13}{'acc':>6}{'ECE':>7}{'NLL':>7}{'Brier':>7}"
          f"{'AUROC_H':>9}{'AUROC_MI':>10}{'mean H':>8}{'mean MI':>9}")
    for r in rows:
        print(f"{r['test_set']:<10}{r['method']:<13}{r['accuracy']:6.3f}{r['ece']:7.3f}{r['nll']:7.3f}"
              f"{r['brier']:7.3f}{r['auroc_entropy']:9.3f}{r['auroc_mutual_info']:10.3f}"
              f"{r['mean_entropy']:8.3f}{r['mean_mutual_info']:9.4f}")

    # ---- figures ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    # (a) reliability diagram, axial test, softmax vs temperature scaled
    for name, c in [("softmax", "tab:red"), ("temp_scaled", "tab:blue")]:
        p, _, y = store[("axial", name)]
        mids, accs, cnt = uq.reliability(p, y)
        ok = cnt > 0
        ax[0].plot(mids[ok], accs[ok], "o-", c=c, label=f"{name} (ECE {uq.ece(p, y):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax[0].set(xlabel="confidence", ylabel="accuracy", title="(a) Reliability, axial test")
    ax[0].legend(fontsize=8)
    # (b) risk-coverage, axial test
    for name in methods:
        p, u, y = store[("axial", name)]
        cov, risk = uq.risk_coverage(u, p, y)
        ax[1].plot(cov, risk, label=name)
    ax[1].set(xlabel="coverage (fraction of images kept, most certain first)", ylabel="error rate",
              title="(b) Risk-coverage, axial test")
    ax[1].legend(fontsize=8)
    # (c) entropy distributions across test sets (MC dropout)
    for view, c in [("axial", "tab:green"), ("coronal", "tab:orange"), ("sagittal", "tab:purple")]:
        _, u, _ = store[(view, "mc_dropout")]
        ax[2].hist(u.numpy(), bins=40, alpha=0.5, density=True, color=c, label=view)
    ax[2].set(xlabel="predictive entropy (MC dropout)", ylabel="density",
              title="(c) Uncertainty rises under shift?")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures.png", dpi=120)
    print(f"\nsaved {out/'metrics.csv'} and {out/'figures.png'}")


if __name__ == "__main__":
    main()
