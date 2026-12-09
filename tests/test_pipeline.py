"""Automated verification for training artifacts, predict.py, and FastAPI app."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as service
from app import app
from predict import load_model, predict
from train import clean_and_deduplicate, dataset_fingerprint, load_messages, mask_sensitive, normalize_for_dedup

ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "SMSSpamCollection"
EXPECTED_ARTIFACTS = {
    "model.joblib",
    "exploration.json",
    "exploration.png",
    "evaluation.png",
    "metrics.json",
    "misclassified_examples.csv",
}


def test_eda_cleaning_prevents_duplicates() -> None:
    raw = load_messages(DATA)
    assert len(raw) == 5574
    cleaned, summary = clean_and_deduplicate(raw)
    assert summary["rows_loaded"] == 5574
    assert summary["exact_duplicate_rows_removed"] == 403
    assert summary["total_duplicate_rows_removed"] >= 403
    assert normalize_for_dedup(cleaned["text"]).duplicated().sum() == 0
    X_train, X_test, y_train, y_test = train_test_split(
        cleaned.text, cleaned.label, test_size=0.2, stratify=cleaned.label, random_state=42
    )
    assert set(normalize_for_dedup(X_train)).isdisjoint(normalize_for_dedup(X_test))
    assert y_train.value_counts().to_dict() == {"ham": 3613, "spam": 514}
    assert y_test.value_counts().to_dict() == {"ham": 904, "spam": 128}


def test_duplicate_report_does_not_double_count_conflicting_rows() -> None:
    rows = [(label, f"{label} unique {i}") for label in ("ham", "spam") for i in range(6)]
    rows += [
        ("ham", "same"), ("spam", "same"), ("ham", " SAME "),
        ("ham", "copy"), ("ham", "copy"), ("ham", "COPY "),
        ("spam", " \t"),
    ]
    clean, summary = clean_and_deduplicate(pd.DataFrame(rows, columns=["label", "text"]))
    assert summary["conflicting_label_rows_removed"] == 3
    assert summary["exact_duplicate_rows_found"] == 2
    assert summary["exact_duplicate_rows_removed"] == 1
    assert summary["whitespace_case_near_duplicates_removed"] == 1
    assert summary["empty_messages_removed"] == 1
    assert len(clean) == 13
    assert "same" not in set(normalize_for_dedup(clean.text))


def test_loader_keeps_tabs_and_unicode_line_separators_in_message(tmp_path: Path) -> None:
    path = tmp_path / "sms.txt"
    path.write_bytes("HAM\tone\u2028two\tthree\r\nspam\t\r\n".encode("utf-8-sig"))
    assert load_messages(path).to_records(index=False).tolist() == [
        ("ham", "one\u2028two\tthree"), ("spam", "")
    ]
    path.write_text("invalid\tmessage\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown label"):
        load_messages(path)


def test_mask_sensitive_redacts_pii() -> None:
    sample = "Call 07808726822 or visit https://example.com, email a@b.com, PO BOX 123, WC1N 3XX, £500"
    masked = mask_sensitive(sample)
    assert "07808726822" not in masked
    assert "https://example.com" not in masked
    assert "a@b.com" not in masked
    assert "WC1N 3XX" not in masked
    assert "£500" not in masked


def test_artifacts_exist_and_metrics_valid() -> None:
    for name in EXPECTED_ARTIFACTS:
        assert (ARTIFACTS / name).is_file(), f"Missing artifact: {name}"
    assert not (ARTIFACTS / "cleaned_messages.csv").exists()

    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dataset_sha256_lf"] == dataset_fingerprint(DATA)
    assert metrics["split"]["normalized_text_overlap"] == 0
    assert metrics["cv_settings"] == {"n_splits": 5, "shuffle": True, "random_state": 42}
    cv = metrics["cross_validation"]
    assert set(cv) == {"dummy", "naive_bayes", "logistic_regression"}
    assert cv["dummy"]["spam_recall"]["mean"] == 0
    assert metrics["selected_model"] == max(
        cv, key=lambda name: tuple(cv[name][f"spam_{score}"]["mean"] for score in ("f1", "recall", "precision"))
    )
    test = metrics["test"]
    tn, fp, fn, tp = np.array(test["confusion_matrix"]).ravel()
    assert dict(zip(test["confusion_matrix_labels"], (tn + fp, fn + tp))) == metrics["split"]["test_class_counts"]
    assert test["accuracy"] == pytest.approx((tn + tp) / (tn + fp + fn + tp))
    assert test["spam_precision"] == pytest.approx(tp / (tp + fp))
    assert test["spam_recall"] == pytest.approx(tp / (tp + fn))
    assert test["spam_f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
    with (ARTIFACTS / "misclassified_examples.csv").open(encoding="utf-8", newline="") as file:
        errors = list(csv.DictReader(file))
    assert len(errors) == fp + fn >= 3
    for row in errors:
        assert row["text"] and row["actual"] != row["predicted"]
        assert (float(row["spam_score"]) > 0.5) == (row["predicted"] == "spam")

    operating_point = metrics["operating_point"]
    assert operating_point["spam_score_cutoff"] == 0.5
    low, default, high = operating_point["oof_threshold_comparison"]
    assert low["false_positives"] >= default["false_positives"] >= high["false_positives"]
    assert low["false_negatives"] <= default["false_negatives"] <= high["false_negatives"]


def run_cli(script: str, *args: str | Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, args)],
        cwd=ROOT, capture_output=True, encoding="utf-8", timeout=120
    )


def test_retrain_matches_committed_report_and_pipeline(tmp_path: Path) -> None:
    run = run_cli("train.py", "--data", DATA, "--output-dir", tmp_path)
    assert run.returncode == 0, run.stderr
    assert {file.name for file in tmp_path.iterdir()} == EXPECTED_ARTIFACTS
    committed = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    rebuilt = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    for key in ("dataset_sha256_lf", "split", "selected_model", "cross_validation", "operating_point", "test"):
        assert rebuilt[key] == committed[key]
    original_model = load_model()
    rebuilt_model = load_model(tmp_path / "model.joblib")
    assert list(rebuilt_model.named_steps) == ["tfidf", "model"]
    examples = ["Dinner is ready.", (ROOT / "example_sms.txt").read_text(encoding="utf-8")]
    np.testing.assert_allclose(
        original_model.predict_proba(examples), rebuilt_model.predict_proba(examples), rtol=1e-5, atol=1e-7
    )


def test_cli_input_modes(tmp_path: Path) -> None:
    ok = run_cli("predict.py", "--file", ROOT / "example_sms.txt")
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["label"] == "spam"
    positional = run_cli("predict.py", "Dinner is ready.")
    assert positional.returncode == 0, positional.stderr
    assert json.loads(positional.stdout)["label"] == "ham"
    ambiguous = run_cli("predict.py", "Hello", "--file", ROOT / "example_sms.txt")
    assert ambiguous.returncode == 2
    assert "exactly one input" in ambiguous.stderr
    missing = run_cli("predict.py", "--file", tmp_path / "missing.txt")
    assert missing.returncode == 1
    assert "Traceback" not in missing.stderr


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


def test_predict_missing_model_raises_but_blank_needs_no_model() -> None:
    path = ROOT / "artifacts" / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError):
        predict("hello", model_path=path)
    assert predict(" ", model_path=path)["label"] == "ham"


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
    for name in ("model.joblib", "cleaned_messages.csv", "metrics.json"):
        assert client.get(f"/artifacts/{name}").status_code == 404

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    ok_resp = client.post(
        "/predict",
        json={"message": (ROOT / "example_sms.txt").read_text(encoding="utf-8").strip()},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["label"] == "spam"

    blank_resp = client.post("/predict", json={"message": ""})
    assert blank_resp.status_code == 200
    assert blank_resp.json()["label"] == "ham"

    for invalid_val in (123, True, None, ["text"]):
        bad_resp = client.post("/predict", json={"message": invalid_val})
        assert bad_resp.status_code == 422


def test_api_handles_missing_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(service, "predict", lambda text: predict(text, tmp_path / "missing.joblib"))
    response = TestClient(app).post("/predict", json={"message": "hello"})
    assert response.status_code == 503
    assert "train.py" in response.json()["detail"]
