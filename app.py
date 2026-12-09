"""Optional FastAPI endpoint for SMS spam prediction."""
from fastapi import FastAPI
from pydantic import BaseModel, StrictStr

from predict import predict

app = FastAPI(title="SMS Spam Detection", version="1.0.0")


class PredictionRequest(BaseModel):
    message: StrictStr


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_sms(request: PredictionRequest):
    """Classify one SMS. Invalid non-string JSON values receive HTTP 422."""
    return predict(request.message)
