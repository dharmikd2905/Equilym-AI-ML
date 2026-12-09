"""Automated verification for training artifacts, predict.py, and FastAPI app."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app
from predict import predict
from train import clean_and_deduplicate, load_messages, mask_sensitive, normalize_for_dedup


def test_eda_cleaning_prevents_duplicates() -> None:
    raw = load_messages(ROOT / "SMSSpamCollection")
    assert len(raw) == 5574
    cleaned, summary = clean_and_deduplicate(raw)
    assert summary["rows_loaded"] == 5574
    assert summary["exact_duplicate_rows_removed"] == 403
    assert summary["total_duplicate_rows_removed"] >= 403
    assert normalize_for_dedup(cleaned["text"]).duplicated().sum() == 0


def test_mask_sensitive_redacts_pii() -> None:
    sample = "Call 07808726822 or visit https://example.com, email a@b.com, PO BOX 123, WC1N 3XX, £500"
    masked = mask_sensitive(sample)
    assert "07808726822" not in masked
    assert "https://example.com" not in masked
    assert "a@b.com" not in masked
    assert "WC1N 3XX" not in masked
    assert "£500" not in masked


def test_artifacts_exist_and_metrics_valid() -> None:
    artifacts = ROOT / "artifacts"
    for name in (
        "model.joblib",
        "exploration.json",
        "exploration.png",
        "evaluation.png",
        "metrics.json",
        "cleaned_messages.csv",
        "misclassified_examples.csv",
    ):
        assert (artifacts / name).exists(), f"Missing artifact: {name}"

    metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["selected_model"] in {"dummy", "naive_bayes", "logistic_regression"}
    assert metrics["test"]["accuracy"] > 0.95
    assert metrics["test"]["spam_f1"] > 0.90


def test_predict_valid_and_edge_cases() -> None:
    spam_text = (ROOT / "example_sms.txt").read_text(encoding="utf-8").strip()
    spam_res = predict(spam_text)
    assert spam_res["label"] == "spam"
    assert abs(sum(spam_res["probabilities"].values()) - 1.0) < 1e-6

    ham_res = predict("Hey, are we still meeting for lunch at 1pm?")
    assert ham_res["label"] == "ham"
    assert abs(sum(ham_res["probabilities"].values()) - 1.0) < 1e-6

    for blank in ("", "   \t\n "):
        res = predict(blank)
        assert res["label"] == "ham"
        assert res["probabilities"] == {"ham": 1.0, "spam": 0.0}


@pytest.mark.parametrize("bad_input", [None, 123, 45.6, ["spam"], {"message": "hi"}])
def test_predict_rejects_non_string_types(bad_input) -> None:
    with pytest.raises(TypeError):
        predict(bad_input)


def test_predict_missing_model_raises() -> None:
    with pytest.raises(FileNotFoundError):
        predict("hello", model_path=ROOT / "artifacts" / "does_not_exist.joblib")


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "SMS Spam Detection" in home.text

    report = client.get("/api/report")
    assert report.status_code == 200
    report_data = report.json()
    assert report_data["metrics"]["selected_model"] == "logistic_regression"
    assert len(report_data["misclassified_examples"]) >= 3

    fig = client.get("/artifacts/exploration.png")
    assert fig.status_code == 200

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    ok_resp = client.post(
        "/predict",
        json={"message": "Free entry in 2 a wkly comp to win FA Cup final tkts"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["label"] == "spam"

    blank_resp = client.post("/predict", json={"message": ""})
    assert blank_resp.status_code == 200
    assert blank_resp.json()["label"] == "ham"

    for invalid_val in (123, True, None, ["text"]):
        bad_resp = client.post("/predict", json={"message": invalid_val})
        assert bad_resp.status_code == 422
