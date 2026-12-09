"""FastAPI web UI and prediction API for SMS Spam Detection."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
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
- **TF-IDF + Balanced Logistic Regression Pipeline:** `(1, 2)`-gram sublinear TF-IDF fit strictly inside training folds.
- **Strict Input Validation:** Non-string `message` payloads are rejected with `HTTP 422`; blank strings return a documented safe `ham` default.
"""

app = FastAPI(
    title="SMS Spam Detection — Set D",
    description=API_DESCRIPTION,
    version="1.1.0",
)

if ARTIFACTS_DIR.exists():
    app.mount("/artifacts", StaticFiles(directory=ARTIFACTS_DIR), name="artifacts")


class PredictionRequest(BaseModel):
    """Request payload for single-SMS classification."""

    message: StrictStr = Field(
        ...,
        description="Plain-text SMS message to classify. Non-string values return HTTP 422.",
        examples=["Congratulations! You have won a prize. Reply now to claim your reward."],
    )


class PredictionResponse(BaseModel):
    """Predicted label and class probabilities."""

    label: str = Field(..., examples=["spam"])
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
)
def predict_sms(request: PredictionRequest) -> dict:
    """Classify one SMS message as `ham` or `spam` with class probabilities."""
    return predict(request.message)
