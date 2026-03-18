from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# 📦 Format des données d'entrée
class InputData(BaseModel):
    A: float
    B: float

# 🔁 Charger les modèles
model_reg = joblib.load("model_AB.pkl")         # régression Y
model_cluster = joblib.load("model_cluster.pkl")# clustering
scaler = joblib.load("scaler_cluster.pkl")      # scaler pour clustering

# 🔮 Route pour prédiction Y
@app.post("/predict")
def predict_y(data: InputData):
    X = np.array([[data.A, data.B]])
    Y_pred = model_reg.predict(X)
    return {"prediction": float(Y_pred[0])}

# 🧩 Route pour prédiction cluster
@app.post("/classe")
def predict_cluster(data: InputData):
    X = np.array([[data.A, data.B]])
    X_scaled = scaler.transform(X)  # ⚡ Très important
    cluster = model_cluster.predict(X_scaled)
    return {"cluster": int(cluster[0] + 1)}  # pour avoir 1,2,3