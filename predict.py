"""Predict land cover for one 13-band GeoTIFF tile.

    python predict.py path/to/tile.tif [--model models/terravision_model.pkl]
    python predict.py path/to/tile.tif --geojson

Confidence is temperature-calibrated when the model metadata carries a
temperature fitted on the validation split (see evaluate.py).
"""
import argparse
import json

import terravision as tv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("--model", default="models/terravision_model.pkl")
    ap.add_argument("--geojson", action="store_true",
                    help="output a GeoJSON Feature (UTM polygon) instead of JSON")
    args = ap.parse_args()
    model, meta = tv.load_model(args.model)
    result = tv.predict_tile(model, meta["classes"], tv.load_tile(args.tile),
                             temperature=meta.get("temperature", 1.0))
    if args.geojson:
        result = tv.prediction_geojson(result, tv.tile_georeference(args.tile))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
