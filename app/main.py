import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from app.schemas import HouseFeatures
from app.config import ALLOWED_CITIES

app = FastAPI()
model = joblib.load("model/model.joblib")

@app.post("/predict")
def predict(features: HouseFeatures):

    # ❌ reject unknown cities
    if features.location not in ALLOWED_CITIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown location. Allowed: {ALLOWED_CITIES}"
        )

    input_data = pd.DataFrame([{
        "area": features.area,
        "bhk": features.bhk,
        "bathrooms": features.bathrooms,
        "location": features.location
    }])

    prediction = model.predict(input_data)[0]

    return {"predicted_price": round(float(prediction), 2)}