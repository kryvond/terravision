"""PyTorch CNN for GPU training on 13-band EuroSAT-MS.

STATUS: UNTRAINED. No CNN weights are shipped and no CNN accuracy is
claimed anywhere in this repo. The model shipped in models/ was trained
on CPU with gradient-boosted spectral features (see train.py). This CNN
is the GPU upgrade path: same 70/15/15 stratified split, seed 42,
validation early stopping. Train it on a GPU and report its held-out
test result before quoting any CNN number.

GPU run:
    !pip install -q tifffile
    !python cnn.py --data-dir /content/data --epochs 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import terravision as tv


def build_net(num_classes: int = 10):
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
            nn.MaxPool2d(2))

    return nn.Sequential(
        block(13, 32), block(32, 64), block(64, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(0.3), nn.Linear(128, num_classes))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset

    from train import collect_files, download_dataset

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    root = download_dataset(Path(args.data_dir))
    if not (root / "Forest").exists():
        root = [d for d in root.iterdir() if (d / "Forest").exists()][0]
    paths, y, classes = collect_files(root, None)

    from sklearn.model_selection import train_test_split
    idx = np.arange(len(paths))
    tr, temp = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
    va, te = train_test_split(temp, test_size=0.50, stratify=y[temp], random_state=42)

    class Tiles(Dataset):
        def __init__(self, ids, augment=False):
            self.ids, self.augment = ids, augment

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            tile = tv.load_tile(paths[self.ids[i]])
            if self.augment and np.random.rand() < 0.5:
                tile = tile[:, ::-1].copy()
            if self.augment and np.random.rand() < 0.5:
                tile = tile[::-1].copy()
            return torch.from_numpy(tile.transpose(2, 0, 1)), int(y[self.ids[i]])

    loaders = {name: DataLoader(Tiles(ids, name == "train"), args.batch,
                                shuffle=name == "train", num_workers=2)
               for name, ids in [("train", tr), ("val", va), ("test", te)]}
    net = build_net(len(classes)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    best_val, stale = float("inf"), 0

    def evaluate(loader):
        net.eval(); total_loss = correct = n = 0
        with torch.no_grad():
            for x, labels in loader:
                x, labels = x.to(device), labels.to(device)
                logits = net(x)
                total_loss += loss_fn(logits, labels).item() * len(labels)
                correct += (logits.argmax(1) == labels).sum().item()
                n += len(labels)
        return total_loss / n, correct / n

    for epoch in range(1, args.epochs + 1):
        net.train()
        for x, labels in loaders["train"]:
            x, labels = x.to(device), labels.to(device)
            opt.zero_grad()
            loss_fn(net(x), labels).backward()
            opt.step()
        sched.step()
        val_loss, val_acc = evaluate(loaders["val"])
        print(f"epoch {epoch}: val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_loss < best_val - 1e-4:
            best_val, stale = val_loss, 0
            torch.save({"state_dict": net.state_dict(), "classes": classes,
                        "bands": tv.BANDS}, "models/terravision_cnn.pt")
        else:
            stale += 1
            if stale >= 6:
                print("Early stopping.")
                break
    ckpt = torch.load("models/terravision_cnn.pt", map_location=device)
    net.load_state_dict(ckpt["state_dict"])
    _, test_acc = evaluate(loaders["test"])  # test once
    print(f"TEST accuracy={test_acc:.4f}")


if __name__ == "__main__":
    main()
