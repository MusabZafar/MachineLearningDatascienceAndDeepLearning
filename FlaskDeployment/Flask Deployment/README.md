# Digit recognition demo

Use Python 3.13 and an isolated environment. Install `requirements.txt` here, or the root `requirements-ml.txt` for notebook training.

1. Run `PCA Image Classification/PCA.ipynb` from its own directory. It downloads MNIST from OpenML, evaluates PCA/logistic regression, and exports `digit_pipeline.joblib` into this folder. The default reproducible teaching run uses 10,000 stratified MNIST rows. Set MNIST_MAX_SAMPLES=0 for all 70,000 rows; full training is CPU intensive. Do not copy the old separate pickle files into the app.
2. Start `python app.py` from this directory, or pass its absolute path from elsewhere.
3. Open http://127.0.0.1:5000. Choose a sample from `sample images/`.
4. Run `python -m pytest tests -q` for offline request tests.

Images must be PNG/JPEG, exactly 28 by 28 pixels, under 2 MB, with light strokes on a dark background. Invalid inputs return 400, oversized requests 413, and an unavailable trained model 503. Requests are decoded in memory; no upload files are saved. The response is JSON: `{"digit": "5"}`.

Only load artifacts you generated locally from trusted code. The app is a local educational demo, not a medical, identity, or production recognition service. Accuracy depends on matching MNIST preprocessing. The training and inference environments must use matching package versions.
