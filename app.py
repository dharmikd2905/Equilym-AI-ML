"""FastAPI web UI and prediction API for SMS Spam Detection."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StrictStr

from predict import predict

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

API_DESCRIPTION = """
Leakage-safe NLP classifier for binary SMS spam detection (**ham** vs. **spam**) built on the
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

### Features
- **Interactive Web UI:** Available at [`/`](/) for live classification, EDA charts, CV metrics, and error analysis.
- **TF-IDF + classifier Pipeline:** `(1, 2)`-gram sublinear TF-IDF fit strictly inside each training fold.
- **Strict Input Validation:** Non-string `message` payloads are rejected with `HTTP 422`; blank strings return a documented `ham` fallback.
"""

app = FastAPI(
    title="SMS Spam Detection — Set D",
    description=API_DESCRIPTION,
    version="1.2.0",
)


class PredictionRequest(BaseModel):
    """Request payload for single-SMS classification."""

    message: StrictStr = Field(
        ...,
        description="Plain-text SMS message to classify. Non-string values return HTTP 422.",
        examples=["Congratulations! You have won a prize. Reply now to claim your reward."],
    )


class PredictionResponse(BaseModel):
    """Predicted label and class probabilities."""

    label: Literal["ham", "spam"] = Field(..., examples=["spam"])
    probabilities: dict[str, float] = Field(..., examples=[{"ham": 0.0081, "spam": 0.9919}])
    note: str | None = Field(default=None, description="Optional operational note (e.g., blank-input default).")


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_misclassifications(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the interactive SMS Spam Detection web dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/artifacts/{filename}", include_in_schema=False)
def report_figure(filename: str) -> FileResponse:
    """Serve the dashboard figures, not the rest of the artifact directory."""
    if filename not in {"exploration.png", "evaluation.png"}:
        raise HTTPException(status_code=404, detail="Figure not found.")
    path = ARTIFACTS_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/health", summary="Health check", tags=["System"])
def health() -> dict[str, str]:
    """Verify the API service is running."""
    return {"status": "ok"}


@app.get("/api/report", summary="Get evaluation report and EDA summary", tags=["Reporting"])
def get_report() -> dict:
    """Return saved EDA stats, cross-validation/test metrics, and masked error examples."""
    return {
        "exploration": _load_json(ARTIFACTS_DIR / "exploration.json"),
        "metrics": _load_json(ARTIFACTS_DIR / "metrics.json"),
        "misclassified_examples": _load_misclassifications(ARTIFACTS_DIR / "misclassified_examples.csv"),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    response_model_exclude_none=True,
    summary="Classify one plain-text SMS",
    tags=["Inference"],
    responses={503: {"description": "Trained pipeline unavailable"}},
)
def predict_sms(request: PredictionRequest) -> dict:
    """Classify one SMS message as `ham` or `spam` with class probabilities."""
    try:
        return predict(request.message)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Trained model unavailable. Run train.py first.") from exc
