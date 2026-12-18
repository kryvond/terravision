"""Export the shipped gradient-boosting model to ONNX (Kryvond Space).

    pip install skl2onnx onnxruntime
    python export_onnx.py [--model models/terravision_model.pkl]
                          [--out models/terravision_model.onnx]

Input: float32 feature vector (1, 91) from terravision.extract_features.
Output: class probabilities. Temperature calibration is applied outside
the graph (see terravision.apply_temperature), so exported probabilities
are the raw model probabilities.
"""
import argparse

import terravision as tv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/terravision_model.pkl")
    ap.add_argument("--out", default="models/terravision_model.onnx")
    args = ap.parse_args()

    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError as exc:
        raise SystemExit(
            "skl2onnx not installed: pip install skl2onnx onnxruntime") from exc

    model, meta = tv.load_model(args.model)
    onnx_model = convert_sklearn(
        model, initial_types=[("features", FloatTensorType([1, tv.FEATURE_DIM]))],
        options={id(model): {"zipmap": False}}, target_opset=15)
    with open(args.out, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"wrote {args.out} classes={meta['classes']}")


if __name__ == "__main__":
    main()
