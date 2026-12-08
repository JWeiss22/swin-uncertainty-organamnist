"""MedMNIST organ datasets (abdominal CT slices, 11 organ classes, 28x28 greyscale).

Same 11 organs, three viewing planes:
  OrganAMNIST  axial      <- we train here
  OrganCMNIST  coronal    <- "shifted" test sets: same task, images look different,
  OrganSMNIST  sagittal      like a model meeting data from a new scanner/protocol

Files (~15-40 MB each at 28x28) download automatically into ./data on first use.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

DATASETS = {"axial": "OrganAMNIST", "coronal": "OrganCMNIST", "sagittal": "OrganSMNIST"}
CLASSES = ["bladder", "femur-L", "femur-R", "heart", "kidney-L", "kidney-R",
           "liver", "lung-L", "lung-R", "pancreas", "spleen"]
MEAN, STD = 0.5, 0.25


def load_split(view="axial", split="train", size=28, root="data", max_n=None, seed=0):
    import medmnist  # imported here so the rest of the code works without it
    Path(root).mkdir(exist_ok=True)
    cls = getattr(medmnist, DATASETS[view])
    kw = {} if size == 28 else {"size": size}
    ds = cls(split=split, download=True, root=root, **kw)
    x = torch.from_numpy(ds.imgs.astype(np.float32) / 255.0)[:, None]   # (N,1,H,W) in [0,1]
    x = (x - MEAN) / STD
    y = torch.from_numpy(ds.labels.squeeze(1).astype(np.int64))
    if max_n is not None and max_n < len(y):                            # optional subsample for speed
        idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))[:max_n]
        x, y = x[idx], y[idx]
    return TensorDataset(x, y)


def augment(x, max_shift=2, intensity=0.1):
    """Training augmentation. NO flips: left/right organs (kidney-L vs kidney-R...) are
    separate classes, so a horizontal flip would silently change the correct label."""
    B = x.shape[0]
    pad = F_pad(x, max_shift)
    dy, dx = np.random.randint(0, 2 * max_shift + 1, 2)
    x = pad[:, :, dy:dy + x.shape[2], dx:dx + x.shape[3]]
    scale = 1 + intensity * (2 * torch.rand(B, 1, 1, 1) - 1)
    return x * scale


def F_pad(x, p):
    return torch.nn.functional.pad(x, (p, p, p, p), mode="replicate")
