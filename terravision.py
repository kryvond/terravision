"""TerraVision core: 13-band Sentinel-2 land-cover classification (Kryvond Space).

Model trained in this repo: gradient-boosted trees over per-band spectral
statistics + vegetation/water/built-up indices. A PyTorch CNN for GPU
training lives in cnn.py. No API keys anywhere.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

# EuroSAT multispectral band order as stored in the GeoTIFFs (B8A last).
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07",
         "B08", "B09", "B10", "B11", "B12", "B8A"]
BAND_INDEX = {b: i for i, b in enumerate(BANDS)}

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
           "Industrial", "Pasture", "PermanentCrop", "Residential",
           "River", "SeaLake"]

CLASS_COLORS = {
    "AnnualCrop": "#e6c229", "Forest": "#1b7a43",
    "HerbaceousVegetation": "#7fbf3f", "Highway": "#555555",
    "Industrial": "#b03060", "Pasture": "#b5d99c",
    "PermanentCrop": "#4e9a51", "Residential": "#e07a3f",
    "River": "#2e86de", "SeaLake": "#15467e",
}


def load_tile(path: str | Path) -> np.ndarray:
    """Load a 13-band GeoTIFF tile -> float32 HxWx13 reflectance in ~[0, 1]."""
    import tifffile

    arr = tifffile.imread(str(path)).astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D tile, got shape {arr.shape}")
    if arr.shape[2] != 13 and arr.shape[0] == 13:  # band-first layout
        arr = np.moveaxis(arr, 0, -1)
    if arr.shape[2] != 13:
        raise ValueError(f"expected 13 bands, got shape {arr.shape}")
    if arr.max() > 2.0:  # Sentinel-2 DN = reflectance x 10000
        arr = arr / 10000.0
    return np.clip(arr, 0.0, 1.5)


def _index(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised difference (a-b)/(a+b), safe against zero denominators."""
    denom = a + b
    return np.where(np.abs(denom) > 1e-6, (a - b) / np.maximum(denom, 1e-6), 0.0)


def ndvi(tile: np.ndarray) -> np.ndarray:
    """NDVI from NIR (B08) and Red (B04)."""
    return _index(tile[..., BAND_INDEX["B08"]], tile[..., BAND_INDEX["B04"]])


def spectral_indices(tile: np.ndarray) -> dict[str, np.ndarray]:
    b = {name: tile[..., i] for name, i in BAND_INDEX.items()}
    return {
        "NDVI": _index(b["B08"], b["B04"]),          # vegetation
        "NDWI": _index(b["B03"], b["B08"]),          # water
        "NDBI": _index(b["B11"], b["B08"]),          # built-up
        "NDMI": _index(b["B8A"], b["B11"]),          # moisture
        "EVI_proxy": _index(b["B08"], b["B02"]),     # blue-corrected veg proxy
        "BSI": _index(b["B11"] + b["B04"], b["B08"] + b["B02"]),  # bare soil
    }


def extract_features(tile: np.ndarray) -> np.ndarray:
    """Fixed-length spectral feature vector for one HxWx13 tile."""
    feats: list[float] = []
    flat = tile.reshape(-1, 13)
    feats.extend(flat.mean(axis=0).tolist())
    feats.extend(flat.std(axis=0).tolist())
    feats.extend(np.percentile(flat, 10, axis=0).tolist())
    feats.extend(np.percentile(flat, 50, axis=0).tolist())
    feats.extend(np.percentile(flat, 90, axis=0).tolist())
    for idx in spectral_indices(tile).values():
        feats.extend([float(idx.mean()), float(idx.std()),
                      float(np.percentile(idx, 10)), float(np.percentile(idx, 90))])
    # Texture: gradient magnitude of the red-edge/NIR plane.
    nir = tile[..., BAND_INDEX["B08"]]
    grad = np.hypot(np.gradient(nir, axis=0), np.gradient(nir, axis=1))
    feats.extend([float(grad.mean()), float(grad.std())])
    return np.asarray(feats, dtype=np.float32)


FEATURE_DIM = 13 * 5 + 6 * 4 + 2  # 91


def rgb_composite(tile: np.ndarray) -> np.ndarray:
    """True-colour uint8 image (B04, B03, B02) with percentile stretch."""
    rgb = np.stack([tile[..., BAND_INDEX["B04"]], tile[..., BAND_INDEX["B03"]],
                    tile[..., BAND_INDEX["B02"]]], axis=-1)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return (np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def save_model(model, meta: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"model": model, "meta": meta}, f)


def load_model(path: str | Path):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["meta"]


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature-scale probabilities (calibration; fitted on validation)."""
    if not temperature or abs(temperature - 1.0) < 1e-9:
        return proba
    logits = np.log(np.clip(proba, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=-1, keepdims=True)


def tile_georeference(path: str | Path) -> dict | None:
    """UTM bounds/EPSG from GeoTIFF tags, or None if not georeferenced."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tags = page.tags
        tie, scale, geo = tags.get(33922), tags.get(33550), tags.get(34735)
        if tie is None or scale is None:
            return None
        epsg = None
        if geo is not None:
            keys = list(geo.value)
            for i in range(4, len(keys) - 3, 4):
                if keys[i] == 3072:  # ProjectedCSTypeGeoKey
                    epsg = int(keys[i + 3])
        x0, y0 = float(tie.value[3]), float(tie.value[4])
        sx, sy = float(scale.value[0]), float(scale.value[1])
        h, w = page.shape[0], page.shape[1]
        return {"epsg": epsg, "bounds_utm": [x0, y0 - sy * h, x0 + sx * w, y0],
                "pixel_size_m": [sx, sy]}


def predict_tile(model, classes: list[str], tile: np.ndarray,
                 temperature: float = 1.0) -> dict:
    proba = model.predict_proba(extract_features(tile).reshape(1, -1))[0]
    proba = apply_temperature(proba, temperature)
    order = np.argsort(proba)[::-1]
    nd = ndvi(tile)
    return {
        "predicted_class": classes[int(order[0])],
        "confidence": float(proba[order[0]]),
        "calibrated": bool(temperature and abs(temperature - 1.0) > 1e-9),
        "probabilities": {classes[int(i)]: float(proba[i]) for i in order},
        "ndvi": {"mean": float(nd.mean()), "min": float(nd.min()),
                 "max": float(nd.max())},
    }


def prediction_geojson(result: dict, georef: dict | None) -> dict:
    """GeoJSON Feature for a tile prediction (UTM polygon if georeferenced).

    Coordinates are in the tile's UTM CRS (see properties.epsg), not WGS84.
    """
    geometry = None
    if georef:
        x_min, y_min, x_max, y_max = georef["bounds_utm"]
        ring = [[x_min, y_min], [x_max, y_min], [x_max, y_max],
                [x_min, y_max], [x_min, y_min]]
        geometry = {"type": "Polygon", "coordinates": [ring]}
    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": {
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "calibrated": result.get("calibrated", False),
            "ndvi_mean": result["ndvi"]["mean"],
            "epsg": georef["epsg"] if georef else None,
            "crs_note": "coordinates in tile UTM CRS, not WGS84",
        },
    }
