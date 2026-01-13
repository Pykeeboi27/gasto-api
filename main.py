# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from classifier import classify_expense, LABELS
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Gastos Classifier API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:19006"] for Expo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
