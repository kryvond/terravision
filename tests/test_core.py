import numpy as np

import terravision as tv


def synthetic_tile(seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((64, 64, 13), dtype=np.float32) * 0.4


def test_bands_and_classes():
    assert len(tv.BANDS) == 13 and tv.BANDS[-1] == "B8A"
    assert len(tv.CLASSES) == 10
    assert tv.BAND_INDEX["B08"] == 7 and tv.BAND_INDEX["B04"] == 3


def test_ndvi_range_and_vegetation():
    tile = synthetic_tile()
    tile[..., tv.BAND_INDEX["B08"]] = 0.5   # strong NIR
    tile[..., tv.BAND_INDEX["B04"]] = 0.05  # weak red -> vegetation
    nd = tv.ndvi(tile)
    assert nd.shape == (64, 64)
    assert nd.min() >= -1 and nd.max() <= 1
    assert nd.mean() > 0.7


def test_feature_dim():
    feats = tv.extract_features(synthetic_tile())
    assert feats.shape == (tv.FEATURE_DIM,)
    assert np.isfinite(feats).all()


def test_rgb_composite():
    img = tv.rgb_composite(synthetic_tile())
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8


def test_stratified_split_ratios():
    from sklearn.model_selection import train_test_split
    y = np.repeat(np.arange(10), 100)
    idx = np.arange(len(y))
    tr, temp = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
    va, te = train_test_split(temp, test_size=0.50, stratify=y[temp], random_state=42)
    assert (len(tr), len(va), len(te)) == (700, 150, 150)
    for split in (tr, va, te):  # every class present, proportionally
        assert set(np.bincount(y[split], minlength=10)) == {len(split) // 10}


def test_temperature_calibration():
    proba = np.array([0.9, 0.05, 0.05])
    softened = tv.apply_temperature(proba, 2.0)
    assert softened.sum() == np.float64(1.0) or abs(softened.sum() - 1) < 1e-9
    assert softened[0] < proba[0]  # T>1 softens overconfidence
    assert np.allclose(tv.apply_temperature(proba, 1.0), proba)


def test_geojson_prediction():
    result = {"predicted_class": "Forest", "confidence": 0.9,
              "calibrated": True, "ndvi": {"mean": 0.6}}
    georef = {"epsg": 32632, "bounds_utm": [0.0, 0.0, 640.0, 640.0]}
    feat = tv.prediction_geojson(result, georef)
    assert feat["type"] == "Feature"
    assert feat["geometry"]["type"] == "Polygon"
    assert feat["properties"]["epsg"] == 32632
    assert tv.prediction_geojson(result, None)["geometry"] is None


def test_spatial_block_split_disjoint():
    from evaluate import spatial_block_split
    blocks = [(32, i, 100) for i in range(200)]
    tr, va, te = spatial_block_split(blocks)
    sets = [{blocks[i] for i in s} for s in (tr, va, te)]
    assert not (sets[0] & sets[2]) and not (sets[0] & sets[1])
    assert len(tr) + len(va) + len(te) == 200


def test_onnx_parity_if_available():
    import os
    pytest = __import__("pytest")
    ort = pytest.importorskip("onnxruntime")
    path = os.path.join(os.path.dirname(__file__), "..", "models", "terravision_model.onnx")
    if not os.path.exists(path):
        pytest.skip("ONNX model not present")
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.zeros((1, 91), dtype=np.float32)
    outputs = sess.run(None, {sess.get_inputs()[0].name: x})
    proba = np.asarray(outputs[1], dtype=float).ravel()
    assert proba.shape == (10,)
    assert abs(proba.sum() - 1.0) < 1e-4  # raw probabilities, temperature applied in Python
