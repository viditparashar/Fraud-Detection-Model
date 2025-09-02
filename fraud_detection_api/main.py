from fastapi import FastAPI
import joblib
from feature_engineer import FeatureEngineer
import pandas as pd
import numpy as np


pipeline, best_thresh = joblib.load("fraud_pipeline.pkl")
app = FastAPI()

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    prob = pipeline.predict_proba(df)[:,1][0]
    return {
        "fraud_probability": float(prob),
        "fraud_flag": int(prob >= best_thresh)
    }