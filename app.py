"""Web UI + API.   Run:  uvicorn app:app --reload   then open http://127.0.0.1:8000
GET /          -> interactive page
POST /predict  -> {"text": "..."}  returns label + probabilities
GET /info      -> selected model + test metrics (for the UI header)
"""
import json
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from predict import MODEL_PATH, predict_sms

BASE = Path(__file__).parent
app = FastAPI(title="SMS Spam Detector")
model = joblib.load(MODEL_PATH)


class SMS(BaseModel):
    text: str


@app.get("/")
def home():
    return FileResponse(BASE / "index.html")


@app.get("/info")
def info():
    m = json.loads((BASE / "outputs" / "metrics.json").read_text())
    t = next(r for r in m["test"] if r["model"] == m["selected_model"])
    return {"model": m["selected_model"], "accuracy": t["accuracy"],
            "precision": t["precision_spam"], "recall": t["recall_spam"], "f1": t["f1_spam"]}


@app.post("/predict")
def predict(sms: SMS):
    try:
        return predict_sms(sms.text, model)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
