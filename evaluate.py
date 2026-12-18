"""TerraVision robustness evaluation (Kryvond Space).

Geographic block split, probability calibration, per-class error analysis
and perturbation robustness. Run after train.py:

    python evaluate.py --data-dir ../data/EuroSAT_MS
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import terravision as tv

SEED = 42
BLOCK_M = 50_000  # 50 km spatial blocks


def tile_block(path: Path) -> tuple[int, int, int] | None:
    """(UTM zone, easting block, northing block) from GeoTIFF tags, or None."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        tie = tags.get(33922)          # ModelTiepointTag
        geo = tags.get(34735)          # GeoKeyDirectoryTag
        if tie is None or geo is None:
            return None
        keys = list(geo.value)
        epsg = None
        for i in range(4, len(keys) - 3, 4):
            if keys[i] == 3072:        # ProjectedCSTypeGeoKey
                epsg = keys[i + 3]
        if epsg is None or not (32601 <= epsg <= 32660):
            return None
        zone = epsg - 32600
        easting, northing = tie.value[3], tie.value[4]
        return zone, int(easting // BLOCK_M), int(northing // BLOCK_M)


def spatial_block_split(blocks, seed=SEED, ratios=(0.70, 0.15, 0.15)):
    """Assign whole spatial blocks to train/val/test (no block in two splits).

    Deterministic hash of block id -> split, so neighbouring tiles from the
    same 50 km block can never leak across splits.
    """
    splits = [[], [], []]
    for i, block in enumerate(blocks):
        h = hashlib.md5(f"{seed}:{block}".encode()).digest()
        u = int.from_bytes(h[:4], "little") / 2**32
        splits[0 if u < ratios[0] else 1 if u < ratios[0] + ratios[1] else 2].append(i)
    return [np.asarray(s) for s in splits]


def ece(y, proba, bins=10):
    conf, pred = proba.max(axis=1), proba.argmax(axis=1)
    correct = (pred == y).astype(float)
    total = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf >= lo) & (conf < lo + 1 / bins)
        if m.sum():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(y, proba):
    onehot = np.eye(proba.shape[1])[y]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def temperature_scale(proba, temperature):
    logits = np.log(np.clip(proba, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(y, proba):
    from sklearn.metrics import log_loss

    grid = np.concatenate([[1.0], np.arange(0.3, 3.05, 0.05)])
    losses = [log_loss(y, temperature_scale(proba, t)) for t in grid]
    return float(grid[int(np.argmin(losses))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data/EuroSAT_MS")
    ap.add_argument("--out", default=".")
    ap.add_argument("--robustness-tiles", type=int, default=500)
    args = ap.parse_args()
    out, root = Path(args.out), Path(args.data_dir)
    (out / "results").mkdir(exist_ok=True)

    from train import build_features, collect_files

    paths, y, classes = collect_files(root, None)
    print(f"tiles={len(paths)} classes={classes}")
    X = build_features(paths, Path("/tmp/terravision_features.npz"))

    # Original stratified split (same seed/protocol as train.py).
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(paths))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, stratify=y[idx_temp], random_state=SEED)

    model, meta = tv.load_model(out / "models" / "terravision_model.pkl")

    # ---- Calibration: temperature fitted on validation, measured on test ----
    from sklearn.metrics import accuracy_score, log_loss

    val_proba = model.predict_proba(X[idx_val])
    test_proba = model.predict_proba(X[idx_test])
    temp = fit_temperature(y[idx_val], val_proba)
    cal_test = temperature_scale(test_proba, temp)
    calibration = {
        "method": "temperature scaling fitted on validation split only",
        "temperature": temp,
        "test_before": {"ece": ece(y[idx_test], test_proba),
                        "brier": brier(y[idx_test], test_proba),
                        "logloss": float(log_loss(y[idx_test], test_proba))},
        "test_after": {"ece": ece(y[idx_test], cal_test),
                       "brier": brier(y[idx_test], cal_test),
                       "logloss": float(log_loss(y[idx_test], cal_test))},
        "note": "Accuracy unchanged by temperature scaling; confidence only.",
    }
    print("calibration:", json.dumps(calibration, indent=1))
    meta["temperature"] = temp
    meta["calibration"] = calibration
    tv.save_model(model, meta, out / "models" / "terravision_model.pkl")
    (out / "results" / "calibration.json").write_text(json.dumps(calibration, indent=1))
    _calibration_graph(out, y[idx_test], test_proba, cal_test)

    # ---- Geographic block split: retrain same model type, blocks disjoint ----
    blocks = [tile_block(p) for p in paths]
    have_geo = np.array([b is not None for b in blocks])
    print(f"georeferenced tiles: {have_geo.sum()}/{len(paths)}")
    geo = {"block_size_m": BLOCK_M, "georeferenced_tiles": int(have_geo.sum()),
           "total_tiles": len(paths)}
    if have_geo.all():
        g_train, g_val, g_test = spatial_block_split(blocks)
        geo["split_tiles"] = {"train": len(g_train), "validation": len(g_val), "test": len(g_test)}
        geo["blocks"] = {"train": len({blocks[i] for i in g_train}),
                         "validation": len({blocks[i] for i in g_val}),
                         "test": len({blocks[i] for i in g_test})}
        geo["block_overlap"] = {
            "train_test": len({blocks[i] for i in g_train} & {blocks[i] for i in g_test})}
        geo["test_class_support"] = {classes[c]: int((y[g_test] == c).sum())
                                     for c in range(len(classes))}
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import classification_report

        gmodel = HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=50, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=0.1, random_state=SEED)
        gmodel.fit(X[g_train], y[g_train])
        g_proba = gmodel.predict_proba(X[g_test])
        # Align columns if a class were missing from geographic train split.
        full = np.zeros((len(g_test), len(classes)))
        full[:, gmodel.classes_] = g_proba
        g_pred = full.argmax(axis=1)
        geo["test_accuracy"] = float(accuracy_score(y[g_test], g_pred))
        geo["macro_f1"] = classification_report(
            y[g_test], g_pred, target_names=classes, output_dict=True,
            zero_division=0)["macro avg"]["f1-score"]
        geo["random_split_test_accuracy"] = float(
            accuracy_score(y[idx_test], test_proba.argmax(axis=1)))
        geo["interpretation"] = (
            "Geographic block split holds out whole 50 km UTM blocks, so "
            "neighbouring tiles cannot leak between train and test. This is "
            "the more defensible estimate for new areas; the random-split "
            "figure is a prototype benchmark, not production accuracy.")
    else:
        geo["interpretation"] = "Some tiles lack UTM georeferencing; geographic split not run."
    print("geographic:", json.dumps(geo, indent=1))
    (out / "results" / "geographic_metrics.json").write_text(json.dumps(geo, indent=1))

    # ---- Per-class error analysis (random-split test set) ----
    _error_analysis(out, classes, y[idx_test], test_proba.argmax(axis=1))

    # ---- Robustness / OOD perturbations on a test subset ----
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(idx_test, size=min(args.robustness_tiles, len(idx_test)), replace=False)
    tiles = [tv.load_tile(paths[i]) for i in chosen]
    y_sub = y[chosen]

    def perturbed_acc(transform):
        feats = np.stack([tv.extract_features(transform(t.copy())) for t in tiles])
        return float(accuracy_score(y_sub, model.predict(feats)))

    def drop_band(name):
        def f(t):
            t[..., tv.BAND_INDEX[name]] = 0.0
            return t
        return f

    robustness = {
        "tiles": len(chosen),
        "clean_accuracy": perturbed_acc(lambda t: t),
        "brightness_x0.8": perturbed_acc(lambda t: np.clip(t * 0.8, 0, 1.5)),
        "brightness_x1.2": perturbed_acc(lambda t: np.clip(t * 1.2, 0, 1.5)),
        "gaussian_noise_sigma0.02": perturbed_acc(
            lambda t: np.clip(t + rng.normal(0, 0.02, t.shape).astype(np.float32), 0, 1.5)),
        "gaussian_noise_sigma0.05": perturbed_acc(
            lambda t: np.clip(t + rng.normal(0, 0.05, t.shape).astype(np.float32), 0, 1.5)),
        "drop_B08_NIR": perturbed_acc(drop_band("B08")),
        "drop_B04_Red": perturbed_acc(drop_band("B04")),
        "drop_B11_SWIR": perturbed_acc(drop_band("B11")),
        "note": "Synthetic perturbations of held-out test tiles; a stress test, "
                "not a substitute for new-region / new-season data.",
    }
    print("robustness:", json.dumps(robustness, indent=1))
    (out / "results" / "robustness.json").write_text(json.dumps(robustness, indent=1))
    _robustness_graph(out, robustness)
    print("Done.")


def _calibration_graph(out, y, before, after):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for proba, label in [(before, "before"), (after, "temperature-scaled")]:
        conf, pred = proba.max(axis=1), proba.argmax(axis=1)
        xs, ys = [], []
        for lo in np.linspace(0, 1, 10, endpoint=False):
            m = (conf >= lo) & (conf < lo + 0.1)
            if m.sum() >= 20:
                xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean())
        ax.plot(xs, ys, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.set_xlabel("mean confidence"); ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram (test set)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "results" / "calibration.png", dpi=150)
    plt.close(fig)


def _error_analysis(out, classes, y_true, y_pred):
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j]:
                pairs.append((int(cm[i, j]), classes[i], classes[j],
                              float(cm[i, j] / cm[i].sum())))
    pairs.sort(reverse=True)
    lines = ["# Per-class error analysis (held-out test set)", "",
             "Prototype benchmark on EuroSAT-MS; not production accuracy.", "",
             "## Top confusions", "",
             "| True | Predicted | Tiles | % of true class |",
             "|---|---|---:|---:|"]
    for n, true_c, pred_c, frac in pairs[:12]:
        lines.append(f"| {true_c} | {pred_c} | {n} | {frac:.1%} |")
    lines += ["", "## Reading the errors", "",
              "- Highway is the weakest class: narrow linear features at 10 m "
              "mix with surrounding Residential/Industrial/River pixels.",
              "- AnnualCrop vs PermanentCrop/Pasture confusions are expected "
              "single-date: crop stage and season change spectral signatures.",
              "- Forest and SeaLake are spectrally distinct and near-perfect; "
              "do not generalise that to mixed classes.", ""]
    (out / "results" / "error_analysis.md").write_text("\n".join(lines))
    (out / "results" / "error_analysis.json").write_text(json.dumps(
        [{"true": t, "predicted": p, "tiles": n, "frac_of_true": f}
         for n, t, p, f in pairs[:12]], indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = pairs[:10][::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([f"{t} -> {p}" for _, t, p, _ in top], [n for n, *_ in top], color="#b03060")
    ax.set_xlabel("misclassified test tiles")
    ax.set_title("Top confusions (test set)")
    fig.tight_layout(); fig.savefig(out / "results" / "error_analysis.png", dpi=150)
    plt.close(fig)
    print("top confusions:", pairs[:5])


def _robustness_graph(out, robustness):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = [(k, v) for k, v in robustness.items() if isinstance(v, float)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar([k for k, _ in items], [v for _, v in items], color="#2e86de")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1)
    ax.set_title(f"Robustness stress test ({robustness['tiles']} held-out tiles)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i, (_, v) in enumerate(items):
        ax.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "results" / "robustness.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
