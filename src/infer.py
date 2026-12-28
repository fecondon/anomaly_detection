import numpy as np
from tensorflow.keras.models import load_model
import joblib
from pathlib import Path

# Declare root location
ROOT = Path(__file__).resolve().parent.parent

# Set paths for autoencoder and scaler
MODEL_PATH = ROOT / 'models' / 'autoencoder.keras'
SCALER_PATH = ROOT / 'models' / 'scaler.joblib'
THRESHOLD_PATH = ROOT / 'models' / 'threshold.joblib'

_autoencoder = None
_scaler = None
_threshold = None

def _load():
    global _autoencoder, _scaler, _threshold
    if _autoencoder is None:
        _autoencoder = load_model(MODEL_PATH)
    if _scaler is None:
        _scaler = joblib.load(SCALER_PATH)
    if _threshold is None:
        _threshold = joblib.load(THRESHOLD_PATH)
    return _autoencoder, _scaler, _threshold


def predict_anomaly(input_features, threshold=None):
    """
    Args:
        input_features: 2D numpy array (n_samples x n_features)
        threshold: anomaly threshold
    
    Returns:
        List of dicts with reconstruction_error and is_anomaly
    """
    
    autoencoder, scaler, loaded_threshold = _load()
    if threshold is None:
        threshold = loaded_threshold
    # Check input_features matches expectation of scaler
    input_array = np.asarray(input_features, dtype=float)
    if input_array.ndim != 2:
        raise ValueError(f'Expected 2D input, got {input_array.shape}')
    if input_array.shape[1] != scaler.n_features_in_:
        raise ValueError(f'Expected {scaler.n_features_in_} features, got {input_array.shape[1]} features')
    
    X_scaled = scaler.transform(input_array)
    X_pred = autoencoder.predict(X_scaled)
    reconstruction_error = np.mean(np.square(X_scaled - X_pred), axis=1)

    results = []
    for err in reconstruction_error:
        results.append({
            'reconstruction_error': float(err),
            'is_anomaly': bool(err > threshold)
        })

    return results
