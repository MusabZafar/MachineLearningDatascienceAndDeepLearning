"""Local MNIST demo. Train the trusted pipeline before requesting predictions."""
from io import BytesIO
from pathlib import Path
import warnings
import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

MODEL_PATH = Path(__file__).resolve().with_name("digit_pipeline.joblib")

def create_app(predictor=None, model_path=MODEL_PATH):
    app = Flask(__name__, root_path=str(Path(__file__).resolve().parent))
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    # An injected predictor supports offline testing without reading any pickle.
    app.config["PREDICTOR"] = predictor

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="Image exceeds the 2 MB upload limit."), 413

    @app.post("/predict")
    def predict():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify(error="Choose a PNG or JPEG image."), 400
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(upload.read())) as image:
                    if image.format not in {"PNG", "JPEG"}:
                        return jsonify(error="Only PNG and JPEG images are supported."), 400
                    if image.size != (28, 28):
                        return jsonify(error="Image must be 28 by 28 pixels."), 400
                    pixels = np.asarray(image.convert("L"), dtype=np.float64).reshape(1, 784)
        except (UnidentifiedImageError, OSError, ValueError,
                Image.DecompressionBombError, Image.DecompressionBombWarning):
            return jsonify(error="The image could not be decoded."), 400
        model = app.config["PREDICTOR"]
        if model is None:
            if not Path(model_path).is_file():
                return jsonify(error="Model unavailable. Run the training notebook first."), 503
            # Only load locally generated, trusted artifacts; never uploaded models.
            try:
                model = joblib.load(model_path)
            except Exception:
                app.logger.exception("Model artifact could not be loaded")
                return jsonify(error="Model unavailable. Regenerate it with the documented environment."), 503
        try:
            digit = str(model.predict(pixels)[0])
            if digit not in set("0123456789"):
                raise ValueError("Invalid digit label")
        except Exception:
            app.logger.exception("Digit inference failed")
            return jsonify(error="Prediction failed. Check the trained model."), 500
        return jsonify(digit=digit)

    return app

app = create_app()
if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)
