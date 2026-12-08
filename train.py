"""Train the Swin Transformer on OrganAMNIST (axial CT slices, 11 organs).

  python train.py                         # default: 10k images, 15 epochs, ~20-30 min on a laptop CPU
  python train.py --epochs 2 --max_train 5000      # quick check that everything works
  python train.py --seed 1                # another ensemble member -> runs/swin_seed1.pt
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import augment, load_split
from src.swin import SwinClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_train", type=int, default=10000, help="training images to use (full set: 34561)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(f"runs/swin_seed{args.seed}.pt")
    out.parent.mkdir(exist_ok=True)

    train = load_split("axial", "train", max_n=args.max_train, seed=args.seed)
    val = load_split("axial", "val")
    dl = DataLoader(train, batch_size=args.batch, shuffle=True)
    xv, yv = val.tensors

    model = SwinClassifier(drop=args.dropout, attn_drop=args.dropout, head_drop=2 * args.dropout)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Swin Transformer: {n_params/1e6:.2f}M parameters, {len(train)} training images")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in dl:
            logits = model(augment(x))
            loss = F.cross_entropy(logits, y, label_smoothing=0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            n += len(y)

        model.eval()
        with torch.no_grad():
            val_acc = torch.cat([model(xv[i:i + 512]).argmax(-1) for i in range(0, len(xv), 512)]).eq(yv).float().mean().item()
        flag = ""
        if val_acc > best:
            best = val_acc
            torch.save({"state_dict": model.state_dict(), "dropout": args.dropout}, out)
            flag = "  (saved)"
        print(f"epoch {ep:2d}/{args.epochs}  loss {tot/n:.3f}  train acc {correct/n:.3f}  "
              f"val acc {val_acc:.3f}  {time.time()-t0:.0f}s{flag}")
    print(f"best val accuracy {best:.3f}; model saved to {out}")


if __name__ == "__main__":
    main()
