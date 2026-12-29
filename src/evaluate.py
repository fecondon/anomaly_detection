import numpy as np
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc, f1_score,
    confusion_matrix, precision_score, recall_score
)
from tensorflow.keras.models import load_model
from src.data_loader import generate_synthetic_bids
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / 'models' / 'autoencoder.keras'
SCALER_PATH = ROOT / 'models' / 'scaler.joblib'
THRESHOLD_PATH = ROOT / 'models' / 'threshold.joblib'


def evaluate_autoencoder(plot=True):
    # --- Load model and data ---
    model = load_model(MODEL_PATH)
    df = generate_synthetic_bids(n_samples=50_000, random_state=26)
    X = df.drop(columns=['is_anomaly']).values
    y_true = df['is_anomaly'].values

    # --- Scale data ---
    scaler = joblib.load(SCALER_PATH)
    X_scaled = scaler.transform(X)

    # --- Predict (reconstruct) ---
    X_pred = model.predict(X_scaled)

    # --- Compute reconstruction errors ---
    reconstruction_error = np.mean(np.square(X_scaled - X_pred), axis=1)

    # --- Threshold selection ---
    threshold = joblib.load(THRESHOLD_PATH)

    # --- Predicted anomalies ---
    y_pred = (reconstruction_error > threshold).astype(int)

    # --- Metrics ---
    roc = roc_auc_score(y_true, reconstruction_error)
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, reconstruction_error)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    pr_auc = auc(recall_arr, precision_arr)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f'ROC-AUC: {roc:.4f}')
    print(f'PR-AUC: {pr_auc:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print(f'Threshold: {threshold:.4f}')
    print(f'Confusion Matrix: {cm}')

    # --- Optional Plots ---
    if plot:
        plt.figure(figsize=(10, 5))
        plt.hist(reconstruction_error[y_true == 0], bins=50, alpha=0.6, label='Normal')
        plt.hist(reconstruction_error[y_true == 1], bins=50, alpha=0.6, label='Anomaly')
        plt.axvline(threshold, color='red', linestyle='--', label='Threshold')
        plt.title('Reconstruction Error Distribution')
        plt.xlabel('MSE')
        plt.ylabel('Count')
        plt.legend()
        plt.show()

    # --- Return dataframe with results ---
    df['reconstruction_error'] = reconstruction_error
    df['predicted_anomaly'] = y_pred
    return df, threshold


def compute_reconstruction_error(model, X_val, percentile=95):
    """
    Compute reconstruction error for validation data and return a threshold.

    Args:
        model: Trained autoencoder (tf.keras.Model)
        X_val: Validation data (numpy array)
        percentile: Percentile for threshold (default 95%)

    Returns:
        threshold: Error above which a sample is considered anomalous
    """

    # Reconstruct Validation Data
    X_val_pred = model.predict(X_val)

    # Compute MSE per sample
    reconstruction_error = np.mean(np.square(X_val - X_val_pred), axis=1)

    # Threshold
    threshold = np.percentile(reconstruction_error, percentile)
    return threshold


if __name__ == '__main__':
    evaluate_autoencoder()
