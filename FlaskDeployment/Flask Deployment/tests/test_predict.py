import importlib.util
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("digit_app", Path(__file__).resolve().parents[1] / "app.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def encoded(size=(28, 28), fmt='PNG', level=5):
    stream = BytesIO()
    Image.new('L', size, color=level).save(stream, format=fmt)
    stream.seek(0)
    return stream

class PixelPredictor:
    def predict(self, pixels):
        assert pixels.shape == (1, 784)
        return np.array([str(int(pixels[0, 0]) % 10)])

@pytest.fixture
def app():
    return module.create_app(predictor=PixelPredictor())

def test_home_and_local_assets(app):
    with app.test_client() as client:
        assert client.get('/').status_code == 200
        assert client.get('/static/js/main.js').status_code == 200
        assert b'https://' not in client.get('/').data

def test_valid_image(app):
    with app.test_client() as client:
        response = client.post('/predict', data={'file': (encoded(), 'digit.png')})
        assert response.status_code == 200
        assert response.json == {'digit': '5'}

@pytest.mark.parametrize('image', [lambda: encoded((32, 32)), lambda: BytesIO(b'not an image'), lambda: encoded(fmt='GIF')])
def test_bad_image_returns_json_400(app, image):
    with app.test_client() as client:
        response = client.post('/predict', data={'file': (image(), 'digit.png')})
        assert response.status_code == 400
        assert 'error' in response.json

def test_missing_file_and_get(app):
    with app.test_client() as client:
        assert client.post('/predict').status_code == 400
        assert client.get('/predict').status_code == 405

def test_request_limit(app):
    with app.test_client() as client:
        response = client.post('/predict', data={'file': (BytesIO(b'x' * (2 * 1024 * 1024)), 'large.png')})
        assert response.status_code == 413
        assert 'error' in response.json

def test_unavailable_model(tmp_path):
    app = module.create_app(model_path=tmp_path / 'missing.joblib')
    with app.test_client() as client:
        assert client.post('/predict', data={'file': (encoded(), 'x.png')}).status_code == 503

def test_same_filename_concurrent_requests_are_isolated(app):
    def predict(value):
        with app.test_client() as client:
            return client.post('/predict', data={'file': (encoded(level=value), 'same.png')}).json['digit']
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(predict, range(10))) == list('0123456789')

def test_real_estimator_artifact_from_different_working_directory(tmp_path, monkeypatch):
    import joblib
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    data = np.stack([np.full(784, value) for value in [0, 1, 2, 253, 254, 255]])
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(data, ['0'] * 3 + ['9'] * 3)
    artifact = tmp_path / 'trained.joblib'
    joblib.dump(model, artifact)
    monkeypatch.chdir(tmp_path.parent)
    app = module.create_app(model_path=artifact)
    with app.test_client() as client:
        response = client.post('/predict', data={'file': (encoded(level=255), 'digit.png')})
        assert response.status_code == 200
        assert response.json == {'digit': '9'}
