from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
from src.infer import predict_anomaly

app = FastAPI(title='Autoencoder Anomaly Detection API')

@app.get('/health')
def health():
    return {'status': 'healthy'}


# Define request schema
class InputData(BaseModel):
    features: List[float]


class BatchInput(BaseModel):
    data: List[List[float]]


# Single prediction
@app.post('/predict')
def predict_single(sample: InputData):
    try:
        arr = np.array(sample.features).reshape(1, -1)
        result = predict_anomaly(arr)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return result[0]


# Batch prediction
@app.post('/predict_batch')
def predict_batch(batch: BatchInput):
    try:
        arr = np.array(batch.data)
        results = predict_anomaly(arr)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return results
