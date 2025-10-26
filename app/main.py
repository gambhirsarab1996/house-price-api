# app/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any

from .inference import HousePriceModel

# create FastAPI instance
app = FastAPI(title="House Price Predictor", version="1.0.0")

# load model once at startup
model = HousePriceModel()

# ---- request/response schemas ----
class PredictRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(
        ..., description="Each row is a dictionary of feature:value pairs."
    )

class PredictResponse(BaseModel):
    predictions: List[float]

# ---- endpoints ----
@app.get("/health")
def health():
    """Simple endpoint to verify the app is running."""
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Accepts one or many house feature dictionaries and returns predicted SalePrice.
    Missing features are filled, unknown keys ignored.
    """
    try:
        preds = model.predict(req.rows)
        return {"predictions": preds}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
