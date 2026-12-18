"""Train TerraVision on real multispectral EuroSAT (13-band Sentinel-2).

Protocol: stratified 70/15/15 train/validation/test split, fixed seed.
Validation drives early stopping + best-checkpoint selection. The test set
is evaluated exactly once, after training. No leakage: feature extraction is
per-tile and unsupervised; the model never sees validation/test labels.

Usage:
    python train.py                      # download EuroSAT_MS (2.1 GB) + train
    python train.py --data-dir data/EuroSAT_MS
    python train.py --max-per-class 500  # quicker smoke run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import terravision as tv

ZENODO_URL = "https://zenodo.org/api/records/7711810/files/EuroSAT_MS.zip/content"
ZENODO_MD5 = "091174add3c8e680a49244acf185b9f0"
SEED = 42


def download_dataset(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "EuroSAT_MS.zip"
    if not zip_path.exists() or hashlib.md5(zip_path.read_bytes()).hexdigest() != ZENODO_MD5:
        print(f"Downloading EuroSAT_MS.zip (~2.1 GB) from Zenodo ...")
        urllib.request.urlretrieve(ZENODO_URL, zip_path)
    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    assert md5 == ZENODO_MD5, f"md5 mismatch: {md5}"
    print("md5 verified:", md5)
    extract_dir = data_dir / "EuroSAT_MS"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_dir)
    return extract_dir


def collect_files(root: Path, max_per_class: int | None):
    """Return (paths, labels, class_names); exact-duplicate files removed."""
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    classes = [d.name for d in class_dirs]
    paths, labels, seen = [], [], set()
    for label, d in enumerate(class_dirs):
        files = sorted(d.glob("*.tif"))
        if max_per_class:
            files = files[:max_per_class]
        for f in files:
            digest = hashlib.md5(f.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            paths.append(f)
            labels.append(label)
    return paths, np.asarray(labels), classes


def build_features(paths, cache: Path) -> np.ndarray:
    if cache.exists():
        data = np.load(cache)
        if len(data["X"]) == len(paths):
            print("Using cached features:", cache)
            return data["X"]
    X = np.zeros((len(paths), tv.FEATURE_DIM), dtype=np.float32)
    t0 = time.time()
    for i, p in enumerate(paths):
        X[i] = tv.extract_features(tv.load_tile(p))
        if (i + 1) % 2000 == 0:
            print(f"  features {i + 1}/{len(paths)} ({time.time() - t0:.0f}s)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X)
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", help="dataset root or parent of EuroSAT_MS/")
    ap.add_argument("--out", default=".")
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--max-iter", type=int, default=600)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "simulation").mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    root = data_dir if (data_dir / "Forest").exists() else download_dataset(data_dir)
    if not (root / "Forest").exists():  # zip may nest one level
        nested = [d for d in root.iterdir() if d.is_dir() and (d / "Forest").exists()]
        root = nested[0]
    print("Dataset root:", root)

    paths, y, classes = collect_files(root, args.max_per_class)
    print(f"source=EuroSAT-MS tiles={len(paths)} classes={classes}")

    from sklearn.model_selection import train_test_split

    idx = np.arange(len(paths))
    idx_train, idx_temp = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=SEED)
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=y[idx_temp], random_state=SEED)
    print(f"split train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")
    (out / "results" / "splits.json").write_text(json.dumps({
        "seed": SEED, "ratio": "70/15/15 stratified",
        "train": [str(paths[i]) for i in idx_train],
        "validation": [str(paths[i]) for i in idx_val],
        "test": [str(paths[i]) for i in idx_test]}, indent=1))

    cache = Path("data") / f"features_{len(paths)}.npz"
    X = build_features(paths, cache)

    # Gradient boosting with validation-based early stopping / best checkpoint.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, log_loss

    model = HistGradientBoostingClassifier(
        learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=20,
        l2_regularization=0.1, warm_start=True, random_state=SEED)
    history, best = [], {"val_logloss": float("inf"), "iter": 0}
    step, patience, stale = 25, 6, 0
    best_state = None
    import copy
    for iters in range(step, args.max_iter + 1, step):
        model.set_params(max_iter=iters)
        model.fit(X[idx_train], y[idx_train])
        val_proba = model.predict_proba(X[idx_val])
        val_ll = log_loss(y[idx_val], val_proba)
        val_acc = accuracy_score(y[idx_val], val_proba.argmax(axis=1))
        train_acc = accuracy_score(y[idx_train], model.predict(X[idx_train]))
        history.append({"iter": iters, "train_acc": train_acc,
                        "val_acc": val_acc, "val_logloss": val_ll})
        print(f"iter {iters}: train_acc={train_acc:.4f} val_acc={val_acc:.4f} "
              f"val_logloss={val_ll:.4f}")
        if val_ll < best["val_logloss"] - 1e-4:
            best = {"val_logloss": val_ll, "val_acc": val_acc, "iter": iters}
            best_state = copy.deepcopy(model)
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print("Early stopping.")
                break
    model = best_state
    print("Best checkpoint:", best)

    # Test set: evaluated exactly once.
    from sklearn.metrics import classification_report, confusion_matrix

    test_proba = model.predict_proba(X[idx_test])
    test_pred = test_proba.argmax(axis=1)
    test_acc = accuracy_score(y[idx_test], test_pred)
    report = classification_report(y[idx_test], test_pred,
                                   target_names=classes, output_dict=True)
    cm = confusion_matrix(y[idx_test], test_pred)
    print(f"TEST accuracy={test_acc:.4f} macro-F1={report['macro avg']['f1-score']:.4f}")

    meta = {"classes": classes, "bands": tv.BANDS, "data_source": "EuroSAT-MS",
            "model_type": "HistGradientBoosting on 13-band spectral features",
            "seed": SEED, "split": "70/15/15 stratified",
            "best_iter": best["iter"], "test_accuracy": test_acc}
    tv.save_model(model, meta, out / "models" / "terravision_model.pkl")
    (out / "results" / "metrics.json").write_text(json.dumps({
        "source": "EuroSAT-MS (13-band Sentinel-2, Zenodo 7711810)",
        "tiles": len(paths), "split": {"train": len(idx_train),
        "validation": len(idx_val), "test": len(idx_test)},
        "best_checkpoint": best, "history": history,
        "test_accuracy": test_acc, "classification_report": report,
        "confusion_matrix": cm.tolist(), "classes": classes}, indent=1))
    np.savez(out / "results" / "test_predictions.npz",
             idx_test=idx_test, y_true=y[idx_test], y_pred=test_pred,
             proba=test_proba)
    make_graphs(out, history, cm, classes, report, y)
    make_simulation(out, model, classes, paths, idx_test, y, test_pred)
    print("Done. Model + results + simulation written to", out)


def make_graphs(out, history, cm, classes, report, y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iters = [h["iter"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(iters, [h["train_acc"] for h in history], label="train")
    ax[0].plot(iters, [h["val_acc"] for h in history], label="validation")
    ax[0].set_xlabel("boosting iterations"); ax[0].set_ylabel("accuracy")
    ax[0].set_title("Training / validation accuracy"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(iters, [h["val_logloss"] for h in history], color="crimson")
    ax[1].set_xlabel("boosting iterations"); ax[1].set_ylabel("validation log-loss")
    ax[1].set_title("Validation log-loss (early stopping)"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "results" / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 8))
    norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="left")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalised, test set)")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(out / "results" / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    f1 = [report[c]["f1-score"] for c in classes]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(classes, f1, color=[tv.CLASS_COLORS[c] for c in classes])
    ax.set_ylabel("F1-score"); ax.set_ylim(0, 1)
    ax.set_title("Per-class F1 (test set)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i, v in enumerate(f1):
        ax.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "results" / "per_class_f1.png", dpi=150)
    plt.close(fig)

    counts = np.bincount(y, minlength=len(classes))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(classes, counts, color=[tv.CLASS_COLORS[c] for c in classes])
    ax.set_ylabel("tiles"); ax.set_title("EuroSAT-MS class distribution (real data)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(out / "results" / "class_distribution.png", dpi=150)
    plt.close(fig)


def make_simulation(out, model, classes, paths, idx_test, y, test_pred):
    """Mosaic of held-out test tiles -> RGB | NDVI | coloured land-cover map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(idx_test), size=64, replace=False)
    tiles = [tv.load_tile(paths[idx_test[i]]) for i in chosen]
    h, w = tiles[0].shape[:2]
    rgb = np.zeros((8 * h, 8 * w, 3), dtype=np.uint8)
    ndvi_map = np.zeros((8 * h, 8 * w), dtype=np.float32)
    label_map = np.zeros((8, 8), dtype=int)
    correct = 0
    for n, tile in enumerate(tiles):
        r, c = divmod(n, 8)
        rgb[r * h:(r + 1) * h, c * w:(c + 1) * w] = tv.rgb_composite(tile)
        ndvi_map[r * h:(r + 1) * h, c * w:(c + 1) * w] = tv.ndvi(tile)
        label_map[r, c] = test_pred[chosen[n]]
        correct += int(test_pred[chosen[n]] == y[idx_test[chosen[n]]])
    cmap = ListedColormap([tv.CLASS_COLORS[c] for c in classes])
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
    ax[0].imshow(rgb); ax[0].set_title("Held-out test tiles (true colour)")
    im = ax[1].imshow(ndvi_map, cmap="RdYlGn", vmin=-0.5, vmax=1)
    ax[1].set_title("NDVI (B08-B04)/(B08+B04)"); fig.colorbar(im, ax=ax[1], shrink=.8)
    ax[2].imshow(label_map, cmap=cmap, vmin=0, vmax=len(classes) - 1,
                 interpolation="nearest")
    ax[2].set_title(f"Predicted land-cover map ({correct}/64 tiles correct)")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.legend(handles=[Patch(color=tv.CLASS_COLORS[c], label=c) for c in classes],
               loc="lower center", ncol=5, fontsize=9)
    fig.tight_layout(rect=[0, .07, 1, .94])
    fig.savefig(out / "simulation" / "landcover_simulation.png", dpi=150)
    plt.close(fig)

    # Sample predictions: one correct tile per class where possible.
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
    for label, ax in enumerate(axes.flat):
        hits = [i for i in range(len(idx_test))
                if y[idx_test[i]] == label and test_pred[i] == label]
        i = hits[0] if hits else 0
        tile = tv.load_tile(paths[idx_test[i]])
        result = tv.predict_tile(model, classes, tile)
        ax.imshow(tv.rgb_composite(tile))
        ax.set_title(f"true: {classes[label]}\npred: {result['predicted_class']} "
                     f"({result['confidence']:.1%})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Sample predictions on held-out real EuroSAT-MS tiles")
    fig.tight_layout()
    fig.savefig(out / "simulation" / "sample_predictions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
