import numpy as np
from tensorflow.keras.models import load_model
import joblib
from pathlib import Path

# Declare root location
ROOT = Path(__file__).resolve().parent.parent

# Set paths for autoencoder and scaler
MODEL_PATH = ROOT / 'models' / 'autoencoder.keras'
SCALER_PATH = ROOT / 'models' / 'scaler.joblib'

_autoencoder = None
_scaler = None

def _load():
    global _autoencoder, _scaler
    if _autoencoder is None:
        _autoencoder = load_model(MODEL_PATH)
    if _scaler is None:
        _scaler = joblib.load(SCALER_PATH)
    return _autoencoder, _scaler


def predict_anomaly(input_features, threshold):
    """
    Args:
        input_features: 2D numpy array (n_samples x n_features)
        threshold: anomaly threshold
    
    Returns:
        List of dicts with reconstruction_error and is_anomaly
    """

    autoencoder, scaler = _load()
    X_scaled = scaler.transform(input_features)
    X_pred = autoencoder.predict(X_scaled)
    reconstruction_error = np.mean(np.square(X_scaled - X_pred), axis=1)

    results = []
    for err in reconstruction_error:
        results.append({
            'reconstruction_error': float(err),
            'is_anomaly': bool(err > threshold)
        })

    return results
