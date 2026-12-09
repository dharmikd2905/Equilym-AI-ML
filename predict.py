"""Predict spam/ham for one SMS using the saved complete pipeline."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"


@lru_cache(maxsize=4)
def _load_cached_model(resolved_path: str, mtime_ns: int):
    """Load and cache the serialized sklearn Pipeline, invalidating on file update."""
    del mtime_ns
    return joblib.load(resolved_path)


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Load the serialized Pipeline from disk with mtime-aware caching."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python train.py` first."
        )
    resolved = path.resolve()
    return _load_cached_model(str(resolved), resolved.stat().st_mtime_ns)


def predict(message: str, model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    """Classify a single plain-text SMS message as 'ham' or 'spam' with probabilities."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    if not message.strip():
        return {
            "label": "ham",
            "probabilities": {"ham": 1.0, "spam": 0.0},
            "note": "Empty message; returned the ham fallback without model scoring.",
        }
    model = load_model(model_path)
    labels = list(model.classes_)
    probabilities = model.predict_proba([message])[0]
    index = int(probabilities.argmax())
    return {
        "label": str(labels[index]),
        "probabilities": {str(label): float(prob) for label, prob in zip(labels, probabilities)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="?", default=None, help="Plain-text SMS message to classify")
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional path to a text file containing one SMS message",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    if (args.file is None) == (args.message is None):
        parser.error("Provide exactly one input: a plain-text SMS message or --file <path>.")

    try:
        text = args.file.read_text(encoding="utf-8-sig") if args.file is not None else args.message
        result = predict(text, args.model)
    except (OSError, UnicodeError) as exc:
        parser.exit(1, f"predict.py: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
