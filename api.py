from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import joblib, os, time
import pandas as pd
from src.pipeline import NUMERIC, CATEGORICAL

MODEL_PATH=os.getenv("MODEL_PATH","models/late_delivery_model.joblib")
app=FastAPI(title="Logistics Late Delivery Prediction API",version="1.0.0",
            description="Predicts shipment late-delivery risk for a fictional cold-chain distributor.")
model=None
@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH): model=joblib.load(MODEL_PATH)

class ShipmentInput(BaseModel):
    distance_km: float=Field(ge=0,le=10000)
    package_weight_kg: float=Field(ge=0,le=1000)
    scheduled_delivery_hours: float=Field(gt=0,le=1000)
    event_timestamp: str
    origin_hub: str
    destination_hub: str
    route_id: str
    vehicle_type: Literal["van","truck","refrigerated_truck","bike"]
    warehouse_id: str
    region: str
    traffic_level: Literal["low","medium","high"]
    weather: Literal["clear","rain","fog","storm"]

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":model is not None}

@app.post("/predict")
def predict(item: ShipmentInput):
    if model is None: raise HTTPException(status_code=503,detail="Model not found. Run python train.py first.")
    try:
        ts=pd.to_datetime(item.event_timestamp,utc=True,errors="raise")
        row=item.model_dump()
        row.update(event_hour=ts.hour,event_dayofweek=ts.dayofweek,event_month=ts.month)
        X=pd.DataFrame([{c:row[c] for c in NUMERIC+CATEGORICAL}])
        probability=float(model.predict_proba(X)[0,1])
        threshold=float(os.getenv("DECISION_THRESHOLD","0.5"))
        return {"late_probability":round(probability,4),"threshold":threshold,
                "prediction":"late" if probability>=threshold else "on_time"}
    except Exception as e:
        raise HTTPException(status_code=422,detail=str(e))
