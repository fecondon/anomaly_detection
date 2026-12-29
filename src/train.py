import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import mlflow
import mlflow.keras
from src.model import build_autoencoder
from src.data_loader import generate_synthetic_bids
from src.evaluate import compute_reconstruction_error
import joblib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / 'models' / 'autoencoder.keras'
SCALER_PATH = ROOT / 'models' / 'scaler.joblib'
THRESHOLD_PATH = ROOT / 'models' / 'threshold.joblib'


def train_autoencoder():
    # Set seed for reproducability
    tf.keras.utils.set_random_seed(0)
    tf.config.experimental.enable_op_determinism()

    # Load Data
    df = generate_synthetic_bids()
    X = df.drop(columns=['is_anomaly']).values
    y = df['is_anomaly'].values

    X_normal = X[y == 0]

    X_train, X_val = train_test_split(X_normal, test_size=0.2, random_state=0)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Save scaler
    os.makedirs(ROOT / 'models', exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

    # Set param grid
    param_grid = [
        {
            'encoding_dim': 3,
            'activation': 'relu',
            'optimizer': 'adam',
            'epochs': 50,
            'batch_size': 256
        },
        {
            'encoding_dim': 3,
            'activation': 'leaky_relu',
            'optimizer': 'adam',
            'epochs': 50,
            'batch_size': 256
        },
        {
            'encoding_dim': 2,
            'activation': 'relu',
            'optimizer': 'adam',
            'epochs': 50,
            'batch_size': 256
        },
        {
            'encoding_dim': 3,
            'activation': 'relu',
            'optimizer': 'rmsprop',
            'epochs': 50,
            'batch_size': 256
        },
        {
            'encoding_dim': 3,
            'activation': 'relu',
            'optimizer': 'adam',
            'epochs': 50,
            'batch_size': 128
        },
    ]

    best_model = None
    best_val_loss = float('inf')
    best_params = None
    best_threshold = None

    for params in param_grid:
        run_name = f"enc{params['encoding_dim']}_act{params['activation']}_opt{params['optimizer']}_bs{params['batch_size']}"
        # Start MLFlow Tracking
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)

            # Build Model
            autoencoder = build_autoencoder(
                input_dim=X.shape[1],
                encoding_dim=params['encoding_dim'],
                activation=params['activation'],
                optimizer=params['optimizer']
            )

            # Train Model
            history = autoencoder.fit(
                X_train_scaled, X_train_scaled,
                epochs=params['epochs'],
                batch_size=params['batch_size'],
                validation_data=(X_val_scaled, X_val_scaled),
                verbose=1
            )

            run_best_val_loss = min(history.history['val_loss'])

            # Log Metrics
            for epoch, loss in enumerate(history.history['loss']):
                mlflow.log_metric('train_loss', loss, step=epoch)
            for epoch, val_loss in enumerate(history.history['val_loss']):
                mlflow.log_metric('val_loss', val_loss, step=epoch)

            # Evaluate & Log Threshold
            threshold = compute_reconstruction_error(autoencoder, X_val_scaled, percentile=99.9)
            mlflow.log_metric('anomaly_threshold', threshold)

            if run_best_val_loss < best_val_loss:
                best_val_loss = run_best_val_loss
                best_threshold = threshold
                best_params = params
                best_model = autoencoder

            # Log Model
            mlflow.keras.log_model(autoencoder, 'autoencoder_model')

    best_model.save(MODEL_PATH)
    joblib.dump(best_threshold, THRESHOLD_PATH)
    print(f'Saved model with {best_params} params, and {best_val_loss} loss')

    return best_model, best_params, best_threshold


if __name__ == '__main__':
    train_autoencoder()
