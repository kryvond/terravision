"""TerraVision Gradio demo: upload a 13-band GeoTIFF, get class + NDVI.

    pip install gradio && python app.py [--share]
"""
import argparse

import terravision as tv


def build_app(model_path: str):
    import gradio as gr

    model, meta = tv.load_model(model_path)

    def run(path):
        if not path:
            raise gr.Error("Upload a 13-band GeoTIFF first.")
        tile = tv.load_tile(path)
        result = tv.predict_tile(model, meta["classes"], tile)
        return (result["probabilities"], tv.rgb_composite(tile),
                f"Mean NDVI: {result['ndvi']['mean']:.3f}")

    with gr.Blocks(title="TerraVision") as demo:
        gr.Markdown("# TerraVision — land-cover classification (Kryvond Space)\n"
                    f"Model trained on **{meta['data_source']}**, 13 bands.")
        upload = gr.File(label="13-band GeoTIFF tile", type="filepath")
        btn = gr.Button("Classify")
        probs = gr.Label(label="Class probabilities")
        image = gr.Image(label="True colour (B04/B03/B02)")
        ndvi_text = gr.Textbox(label="NDVI")
        btn.click(run, upload, [probs, image, ndvi_text])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/terravision_model.pkl")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build_app(args.model).launch(share=args.share)
