# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from classifier import classify_expense, LABELS

app = FastAPI(title="Gastos Classifier API")

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    category: str
    confidence: float
    method: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/labels")
def get_labels():
    return {"labels": LABELS}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    res = classify_expense(req.text)
    return PredictResponse(**res)
