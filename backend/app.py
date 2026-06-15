from fastapi import FastAPI
from schemas import MachineData
from preprocess import apply_feature_engineering
import joblib
import numpy as np
import tensorflow as tf

app = FastAPI(title="Anomaly Detection API")

# Carregamento em memória no boot da API
scaler = joblib.load("../models/scaler.pkl")
threshold = float(joblib.load("../models/threshold.pkl"))
model = tf.keras.models.load_model("../models/autoencoder.keras")

@app.get("/health")
def health_check():
    return {"status": "online"}

@app.get("/model-info")
def model_info():
    return {
        "algoritmo": "Autoencoder (Deep Learning)",
        "quantidade_atributos": 11,
        "threshold_calculado": threshold
    }

@app.post("/predict")
def predict(data: MachineData):
    # 1. Pré-processamento
    df_features = apply_feature_engineering(data.model_dump())
    
    # 2. Escalonamento
    scaled_data = scaler.transform(df_features)
    
    # 3. Predição (Reconstrução)
    reconstruction = model.predict(scaled_data)
    
    # 4. Reconstruction Error (MSE)
    mse = np.mean(np.power(scaled_data - reconstruction, 2), axis=1)[0]
    
    # 5. Classificação
    is_anomaly = bool(mse > threshold)
    
    return {
        "anomalia": is_anomaly,
        "score": float(mse),
        "threshold": threshold
    }