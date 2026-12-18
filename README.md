# 🛰️ TerraVision — Multispectral Land-Cover Classification

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dataset](https://img.shields.io/badge/dataset-EuroSAT--MS%20(13--band)-green)
![Geographic test accuracy](https://img.shields.io/badge/geographic%20test%20accuracy-89.25%25-orange)
![Status](https://img.shields.io/badge/status-prototype%20benchmark-yellow)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Kryvond Space](https://img.shields.io/badge/Kryvond-Space-purple)

**TerraVision**, by **Kryvond Space**, is a geospatial AI **prototype benchmark** — not a production classifier. It classifies land cover from **13-band Sentinel-2 multispectral imagery** — not just RGB.
It predicts the land-cover class with confidence, computes real **NDVI**
(NIR B08 + Red B04), and renders coloured land-cover maps.

> Trained and tested on the **real EuroSAT multispectral dataset**
> (27,000 geo-referenced Sentinel-2 tiles, 10 classes). No synthetic data,
> no API keys.

![Land-cover simulation](simulation/landcover_simulation.png)

*Visualisation on held-out test tiles: true colour → NDVI → predicted
land-cover map (61/64 tiles correct). This is a visualisation of test-set
predictions, not independent evidence of accuracy.*

## 📊 Results (prototype benchmark, not production accuracy)

Protocol: **stratified 70/15/15 train/validation/test split**, seed 42,
exact-duplicate tiles removed, validation-driven early stopping and
best-checkpoint selection. The test set was not used for training or model selection; it was later reused only for calibration/error/robustness analysis (no tuning on it).

| Split | Tiles |
|---|---:|
| Train | 18,900 |
| Validation | 4,050 |
| Test | 4,050 |

| Metric | Score |
|---|---:|
| **Geographic block-split test accuracy (headline)** | **89.25%** |
| Geographic macro F1 | 87.10% |
| Random-split test accuracy (optimistic, for comparison) | 93.83% |
| Random-split macro precision / recall / F1 | 93.45% / 93.55% / 93.49% |
| Best checkpoint | iteration 50 (val acc 93.53%, val log-loss 0.193) |

| Class | Precision | Recall | F1 | Test tiles |
|---|---:|---:|---:|---:|
| AnnualCrop | 0.959 | 0.929 | 0.944 | 450 |
| Forest | 0.998 | 0.996 | 0.997 | 450 |
| HerbaceousVegetation | 0.952 | 0.962 | 0.957 | 450 |
| Highway | 0.809 | 0.789 | 0.799 | 375 |
| Industrial | 0.921 | 0.957 | 0.939 | 375 |
| Pasture | 0.924 | 0.933 | 0.929 | 300 |
| PermanentCrop | 0.890 | 0.885 | 0.888 | 375 |
| Residential | 0.953 | 0.947 | 0.950 | 450 |
| River | 0.940 | 0.965 | 0.953 | 375 |
| SeaLake | 1.000 | 0.991 | 0.996 | 450 |

Full metrics: [`results/metrics.json`](results/metrics.json) ·
training log: [`results/train.log`](results/train.log)

![Training curves](results/training_curves.png)
![Confusion matrix](results/confusion_matrix.png)
![Per-class F1](results/per_class_f1.png)
![Sample predictions](simulation/sample_predictions.png)

### Geographic generalisation, calibration, errors, robustness

`evaluate.py` re-checks the model the hard way
([`results/geographic_metrics.json`](results/geographic_metrics.json),
[`results/calibration.json`](results/calibration.json),
[`results/error_analysis.md`](results/error_analysis.md),
[`results/robustness.json`](results/robustness.json)):

| Check | Result |
|---|---|
| Random-split test accuracy | 93.83% (4,050 tiles) |
| **Geographic block-split test accuracy** | **89.25%** (3,926 tiles, macro F1 87.10%) |
| Calibration (temperature 1.05, fitted on validation) | ECE 0.0171 → 0.0123, Brier 0.0926 → 0.0921, log-loss 0.1837 → 0.1829 |

The geographic split holds out whole **50 km UTM blocks** (627 train /
119 validation / 129 test blocks, zero block overlap; all 27,000 tiles are
georeferenced), so neighbouring tiles cannot leak between train and test.
**89.25% is the more defensible estimate for new areas**; 93.83% is a
prototype benchmark on a random split, not production accuracy.

Top confusions: PermanentCrop→Highway (18 tiles), Highway→Industrial (17),
Highway→Residential (16), AnnualCrop→PermanentCrop (15). Highway is the
weakest class (narrow linear features at 10 m); crop classes confuse each
other on single-date imagery.

Robustness stress test (500 held-out tiles, synthetic perturbations — a
stress test, not a substitute for new-region/new-season data): clean
93.6%, brightness ×0.8 78.0%, ×1.2 81.4%, Gaussian noise σ=0.02 51.0%,
σ=0.05 27.4%, dropping NIR B08 33.8%, Red B04 82.0%, SWIR B11 79.6%.
The model depends heavily on NIR and is sensitive to sensor noise; do not
deploy it on imagery with different radiometry without retraining.

![Calibration](results/calibration.png)
![Top confusions](results/error_analysis.png)
![Robustness](results/robustness.png)

## 🧠 Model

Two training paths, same data protocol:

1. **Shipped model** (`models/terravision_model.pkl`, 3.2 MB) — gradient-boosted
   trees over 91 spectral features per tile: per-band mean/std/percentiles for
   all 13 bands, spectral indices (NDVI, NDWI, NDBI, NDMI, EVI-proxy, BSI) and
   NIR texture. Trains on CPU in minutes; this is the model behind the results
   above.
2. **CNN** (`cnn.py`) — PyTorch convolutional network (13-channel input) for
   GPU training, with augmentation, cosine LR schedule and
   validation early stopping. Same 70/15/15 split. **Status: untrained.**
   No CNN weights are shipped and no CNN accuracy is claimed; train it on a
   GPU and measure held-out test accuracy before quoting any CNN number.

Honest limits: tile-level classification, not pixel-level segmentation;
confidence is temperature-calibrated on the validation split (ECE 0.0123 on
test); EuroSAT is European top-of-atmosphere (L1C) Sentinel-2 at 10 m, so
other regions/sensors/processing levels will score lower — the geographic
block-split result (89.25%) is the better guide for new areas, and the
robustness results above show strong sensitivity to noise and NIR loss.

## 🚀 Quick start

### Local

```bash
git clone https://github.com/kryvond/terravision.git
cd terravision
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py                 # downloads EuroSAT-MS (~2.1 GB, md5-verified) + trains
python evaluate.py --data-dir ../data/EuroSAT_MS   # geographic split, calibration, errors, robustness
python predict.py path/to/tile.tif                 # calibrated confidence
python predict.py path/to/tile.tif --geojson       # GeoJSON Feature (UTM polygon)
python api.py                                      # HTTP API: POST /predict (GeoTIFF bytes), ?geojson=1
python export_onnx.py                              # ONNX (raw probabilities; temperature calibration is applied in Python predict/API, not inside the ONNX graph) export (pip install -r requirements-onnx.txt)
python app.py                   # Gradio demo (pip install -r requirements-app.txt)
```


### Predict output

```json
{
  "predicted_class": "PermanentCrop",
  "confidence": 0.9987,  // temperature-calibrated
  "probabilities": { "PermanentCrop": 0.9987, "Highway": 0.0003, "...": "..." },
  "ndvi": { "mean": 0.343, "min": 0.079, "max": 0.553 }
}
```

## 📦 Dataset

**EuroSAT** — Helber, Bischke, Dengel & Borth, *"EuroSAT: A Novel Dataset and
Deep Learning Benchmark for Land Use and Land Cover Classification"*,
IEEE JSTARS 2019 ([doi:10.1109/JSTARS.2019.2918242](https://doi.org/10.1109/JSTARS.2019.2918242)).

- Download: [Zenodo record 7711810](https://zenodo.org/records/7711810)
  (`EuroSAT_MS.zip`, 2.1 GB, md5 `091174add3c8e680a49244acf185b9f0`)
- Official repo: [github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT)
- 27,000 Sentinel-2 tiles, 64×64 px, 13 bands
  (B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A), 10 classes
- Dataset licence: MIT; Sentinel-2 data under the Copernicus open-access policy.
  The dataset itself is **not** redistributed in this repo (`data/` is gitignored).

## 🗂️ Repository structure

```
terravision/
├── terravision.py            # core: tile loading, NDVI/indices, features, predict
├── train.py                  # download + 70/15/15 split + train + graphs + simulation
├── evaluate.py               # geographic block split, calibration, error + robustness analysis
├── cnn.py                    # PyTorch CNN (GPU path, untrained)
├── predict.py                # CLI inference, calibrated confidence, --geojson
├── api.py                    # HTTP inference API (stdlib only)
├── export_onnx.py            # ONNX export of the shipped model
├── app.py                    # Gradio demo
├── requirements.txt          # CPU model deps
├── requirements-cnn.txt      # + PyTorch
├── requirements-app.txt      # + Gradio
├── requirements-onnx.txt     # + skl2onnx / onnxruntime
├── models/
│   ├── terravision_model.pkl # trained model (93.83% random-split, 89.25% geographic)
│   └── terravision_model.onnx
├── results/                  # metrics, geographic/calibration/error/robustness, graphs
├── simulation/               # land-cover map + NDVI + sample predictions
├── tests/                    # unit tests (pytest)
├── CITATION.cff
└── LICENSE                   # MIT
```

## 🧪 Tests

```bash
pip install pytest && python -m pytest -q   # 8 passed
```

## 🤝 Team

Developed by **Kryvond** — Kryvond Space research and engineering team.

## 📄 Licence

MIT — see [`LICENSE`](LICENSE). Dataset © its authors under MIT; Sentinel-2
imagery via the Copernicus programme.
