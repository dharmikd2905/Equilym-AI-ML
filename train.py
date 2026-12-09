"""Train and evaluate reproducible SMS spam classifiers."""
from __future__ import annotations

import argparse
import json
import platform
import re
from hashlib import sha256
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SEED = 42
LABELS = {"ham", "spam"}
LABEL_ORDER = ["ham", "spam"]
TEST_FRACTION = 0.2
CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.5
SCORING = {
    "accuracy": "accuracy",
    "spam_precision": make_scorer(precision_score, pos_label="spam", zero_division=0),
    "spam_recall": make_scorer(recall_score, pos_label="spam", zero_division=0),
    "spam_f1": make_scorer(f1_score, pos_label="spam", zero_division=0),
}
MODEL_DISPLAY_NAMES = {
    "dummy": "Dummy (Most Frequent)",
    "naive_bayes": "Multinomial NB",
    "logistic_regression": "Logistic Regression",
}


def resolve_data_path(data_arg: Path | None) -> Path:
    """Resolve the dataset path, checking common project locations if omitted."""
    if data_arg is not None:
        if not data_arg.exists():
            raise FileNotFoundError(f"Dataset file not found: {data_arg}")
        return data_arg
    for candidate in (Path("SMSSpamCollection"), Path("data/SMSSpamCollection")):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find SMSSpamCollection in project root or data/SMSSpamCollection. "
        "Pass --data <path> explicitly."
    )


def load_messages(path: Path) -> pd.DataFrame:
    """Read UCI's label<TAB>message format, preserving embedded tabs in text."""
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, raw_line in enumerate(source, 1):
            line = raw_line.removesuffix("\n")
            if not line.strip():
                continue
            label, sep, text = line.partition("\t")
            if not sep:
                raise ValueError(f"Line {line_number} has no tab separator")
            label = label.strip().lower()
            if label not in LABELS:
                raise ValueError(f"Line {line_number} has unknown label {label!r}")
            rows.append((label, text))
    if not rows:
        raise ValueError("Dataset contains no labeled messages")
    return pd.DataFrame(rows, columns=["label", "text"])


def normalize_for_dedup(series: pd.Series) -> pd.Series:
    """Normalize whitespace and casing solely to detect near-identical duplicates."""
    return series.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def clean_and_deduplicate(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove empty rows, conflicting-label duplicates, and duplicate texts before splitting."""
    raw_counts = {k: int(v) for k, v in raw.label.value_counts().to_dict().items()}
    empty_count = int(raw.text.str.strip().eq("").sum())
    non_empty = raw.loc[raw.text.str.strip().ne("")].copy()

    exact_duplicates_found = int(non_empty.duplicated(subset="text").sum())
    non_empty["dedup_key"] = normalize_for_dedup(non_empty["text"])
    label_counts = non_empty.groupby("dedup_key").label.nunique()
    conflict_keys = set(label_counts[label_counts > 1].index)
    conflicts_removed = int(non_empty.dedup_key.isin(conflict_keys).sum())
    resolved = non_empty.loc[~non_empty.dedup_key.isin(conflict_keys)]

    exact_repeats = resolved.duplicated(subset="text", keep="first")
    exact_dups_by_class = {
        k: int(v)
        for k, v in resolved.loc[exact_repeats, "label"].value_counts().items()
    }
    exact_dup_count = int(exact_repeats.sum())

    total_dup_count = int(resolved.duplicated(subset="dedup_key", keep="first").sum())
    data = (
        resolved.drop_duplicates(subset="dedup_key", keep="first")
        .drop(columns=["dedup_key"])
        .reset_index(drop=True)
    )
    if set(data.label) != LABELS or data.label.value_counts().min() < CV_FOLDS:
        raise ValueError("Both ham and spam need at least five unique messages after cleaning.")

    lengths = data.text.str.len()
    length_stats = {}
    for cls in ("ham", "spam"):
        s = lengths[data.label == cls]
        length_stats[cls] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std(ddof=1)),
            "min": int(s.min()),
            "p25": float(s.quantile(0.25)),
            "p75": float(s.quantile(0.75)),
            "max": int(s.max()),
        }

    summary = {
        "rows_loaded": int(len(raw)),
        "raw_class_counts": raw_counts,
        "label_mapping": {"ham": "legitimate (negative)", "spam": "unsolicited (positive)"},
        "empty_messages_removed": empty_count,
        "conflicting_label_rows_removed": conflicts_removed,
        "exact_duplicate_rows_found": exact_duplicates_found,
        "exact_duplicate_rows_removed": exact_dup_count,
        "exact_duplicates_by_class": exact_dups_by_class,
        "whitespace_case_near_duplicates_removed": total_dup_count - exact_dup_count,
        "total_duplicate_rows_removed": total_dup_count,
        "rows_after_cleaning": int(len(data)),
        "class_counts": {k: int(v) for k, v in data.label.value_counts().to_dict().items()},
        "message_length_by_class": length_stats,
        "split": {"train_fraction": 1 - TEST_FRACTION, "test_fraction": TEST_FRACTION, "random_state": SEED},
        "duplicate_policy": (
            "Remove empty/whitespace-only messages; drop all rows for normalized texts with "
            "conflicting labels; deduplicate by whitespace- and case-normalized text (retaining "
            "the first raw copy) before splitting so neither exact nor near-identical texts "
            "cross the train/test boundary."
        ),
    }
    return data, summary


def make_pipeline(model) -> Pipeline:
    """Build a leakage-safe TF-IDF + classifier Pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("model", model),
        ]
    )


def mask_sensitive(text: str) -> str:
    """Best-effort redaction of structured identifiers and known corpus names."""
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(r"\bPO\s*BOX\s*[A-Z0-9]+\b", "[POBOX]", text, flags=re.I)
    text = re.sub(r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b", "[POSTCODE]", text, flags=re.I)
    text = re.sub(r"[$£€]\s*\d[\d,.]*|\b\d+(?:\.\d+)?\s?p\b", "[AMOUNT]", text, flags=re.I)
    text = re.sub(r"(?<!\d)(?:\+\d|\(?\d)[\d ().-]{2,}\d(?!\d)", "[PHONE/NUMBER]", text)
    # Redact personal names occurring in held-out corpus error examples.
    text = re.sub(r"\b(?:Lucy|Amy)\b", "[NAME]", text, flags=re.I)
    return text[:240] + ("…" if len(text) > 240 else "")


def plot_exploration(data: pd.DataFrame, out: Path) -> None:
    """Generate EDA figure showing class balance and message-length distributions."""
    lengths = data.text.str.len()
    counts = data.label.value_counts().reindex(["ham", "spam"])
    total = len(data)
    colors = {"ham": "#4682b4", "spam": "#e07a5f"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: Class balance with exact counts & percentages
    bars = axes[0].bar(counts.index, counts.values, color=[colors["ham"], colors["spam"]], width=0.55)
    axes[0].set(title="Class Balance (Cleaned)", xlabel="Label", ylabel="Messages")
    axes[0].set_ylim(0, counts.max() * 1.15)
    for bar, count in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            count + counts.max() * 0.02,
            f"{count:,}\n({count / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Panel 2: Density histogram focused on 0-250 chars with median lines
    bins = np.linspace(0, 250, 26)
    for label in ("ham", "spam"):
        s = lengths[data.label == label]
        axes[1].hist(
            s.clip(upper=250),
            bins=bins,
            density=True,
            alpha=0.55,
            label=f"{label} (median={s.median():.0f})",
            color=colors[label],
        )
        axes[1].axvline(s.median(), color=colors[label], linestyle="--", linewidth=1.6)
    axes[1].set(
        title="Length Density (Clipped at 250 Chars)",
        xlabel="Characters",
        ylabel="Density",
    )
    axes[1].legend(fontsize=8.5)

    # Panel 3: Horizontal boxplot showing full range & outliers
    box_data = [lengths[data.label == "ham"], lengths[data.label == "spam"]]
    bp = axes[2].boxplot(
        box_data,
        vert=False,
        tick_labels=["ham", "spam"],
        patch_artist=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
    )
    for patch, label in zip(bp["boxes"], ("ham", "spam")):
        patch.set_facecolor(colors[label])
        patch.set_alpha(0.65)
    for median in bp["medians"]:
        median.set_color("#1f2933")
        median.set_linewidth(1.8)
    axes[2].set(title="Message Length Spread & Outliers", xlabel="Characters")

    fig.tight_layout()
    fig.savefig(out / "exploration.png", dpi=160)
    plt.close(fig)


def plot_evaluation(results: dict, chosen_name: str, test_metrics: dict, out: Path) -> None:
    """Generate model comparison and held-out confusion matrix figure."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # Panel 1: 5-fold CV comparison
    metric_keys = ["accuracy", "spam_precision", "spam_recall", "spam_f1"]
    metric_labels = ["Accuracy", "Spam Precision", "Spam Recall", "Spam F1"]
    model_names = list(results.keys())
    x = np.arange(len(metric_labels))
    width = 0.25
    palette = ["#9aa5b1", "#5c80bc", "#e07a5f"]

    for idx, (m_name, color) in enumerate(zip(model_names, palette)):
        means = [results[m_name][k]["mean"] for k in metric_keys]
        stds = [results[m_name][k]["std"] for k in metric_keys]
        offset = (idx - 1) * width
        axes[0].bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=MODEL_DISPLAY_NAMES[m_name],
            color=color,
            alpha=0.9,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels, fontsize=9)
    axes[0].set_ylim(0, 1.08)
    axes[0].set(title="5-Fold Stratified CV Comparison (Mean ± Std)", ylabel="Score")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 2: Held-out test confusion matrix
    cm = np.array(test_metrics["confusion_matrix"])
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Predicted ham", "Predicted spam"])
    axes[1].set_yticklabels(["Actual ham", "Actual spam"])
    axes[1].set_title(
        f"Held-Out Test Confusion Matrix ({MODEL_DISPLAY_NAMES[chosen_name]})"
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / row_sums[i, 0] if row_sums[i, 0] else 0.0
            text_color = "white" if cm[i, j] > cm.max() * 0.5 else "#1f2933"
            axes[1].text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1%})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=160)
    plt.close(fig)


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def class_counts(labels: pd.Series) -> dict[str, int]:
    return {label: int(labels.eq(label).sum()) for label in LABEL_ORDER}


def dataset_fingerprint(path: Path) -> str:
    """Hash the source bytes with LF newlines regardless of checkout settings."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def evaluate_models(X_train: pd.Series, y_train: pd.Series) -> tuple[dict, dict, str]:
    """Run 5-fold stratified CV on candidate models and select the best by spam F1."""
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "naive_bayes": MultinomialNB(alpha=0.3),
        "logistic_regression": LogisticRegression(
            max_iter=2000, C=3.0, class_weight="balanced", random_state=SEED
        ),
    }
    results = {}
    for name, estimator in models.items():
        scores = cross_validate(
            make_pipeline(estimator), X_train, y_train, cv=make_cv(), scoring=SCORING, error_score="raise"
        )
        results[name] = {
            metric: {
                "mean": float(np.mean(scores[f"test_{metric}"])),
                "std": float(np.std(scores[f"test_{metric}"], ddof=1)),
            }
            for metric in SCORING
        }
    chosen_name = max(
        results,
        key=lambda n: (
            results[n]["spam_f1"]["mean"],
            results[n]["spam_recall"]["mean"],
            results[n]["spam_precision"]["mean"],
        ),
    )
    return models, results, chosen_name


def evaluate_thresholds(estimator, X_train: pd.Series, y_train: pd.Series) -> list[dict]:
    """Compare review policies on training-only out-of-fold predictions."""
    # cross_val_predict columns follow alphabetical class order: ham, spam.
    spam_scores = cross_val_predict(
        make_pipeline(estimator), X_train, y_train, cv=make_cv(), method="predict_proba"
    )[:, LABEL_ORDER.index("spam")]
    policies = []
    for cutoff in (0.30, DEFAULT_THRESHOLD, 0.70):
        prediction = np.where(spam_scores > cutoff, "spam", "ham")
        tn, fp, fn, tp = confusion_matrix(y_train, prediction, labels=LABEL_ORDER).ravel()
        policies.append(
            {
                "spam_score_cutoff": cutoff,
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "ham_false_positive_rate": float(fp / (tn + fp)),
                "spam_precision": float(precision_score(y_train, prediction, pos_label="spam", zero_division=0)),
                "spam_recall": float(recall_score(y_train, prediction, pos_label="spam", zero_division=0)),
            }
        )
    return policies


def make_error_report(
    X_test: pd.Series, y_test: pd.Series, predictions: np.ndarray, spam_scores: np.ndarray
) -> pd.DataFrame:
    errors = pd.DataFrame(
        {
            "text": X_test.to_numpy(),
            "actual": y_test.to_numpy(),
            "predicted": predictions,
            "spam_score": spam_scores,
        }
    )
    errors = errors.loc[errors.actual != errors.predicted].copy()
    errors["text"] = errors.text.map(mask_sensitive)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="Path to SMSSpamCollection file")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    data_path = resolve_data_path(args.data)
    out = args.output_dir
    raw = load_messages(data_path)
    data, summary = clean_and_deduplicate(raw)

    X_train, X_test, y_train, y_test = train_test_split(
        data.text, data.label, test_size=TEST_FRACTION, stratify=data.label, random_state=SEED
    )
    train_counts, test_counts = class_counts(y_train), class_counts(y_test)
    if min(train_counts.values()) < CV_FOLDS or min(test_counts.values()) < 1:
        raise ValueError("Need five examples of each class in training and one of each in the test split.")
    overlap = set(normalize_for_dedup(X_train)).intersection(normalize_for_dedup(X_test))
    if overlap:
        raise AssertionError("Duplicate message overlap across train/test split")

    models, results, chosen_name = evaluate_models(X_train, y_train)
    threshold_report = evaluate_thresholds(models[chosen_name], X_train, y_train)
    fitted = make_pipeline(models[chosen_name]).fit(X_train, y_train)
    predictions = fitted.predict(X_test)
    spam_scores = fitted.predict_proba(X_test)[:, list(fitted.classes_).index("spam")]

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "spam_precision": float(precision_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "spam_recall": float(recall_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "spam_f1": float(f1_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "confusion_matrix_labels": LABEL_ORDER,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=LABEL_ORDER).tolist(),
    }

    metrics_payload = {
        "dataset_sha256_lf": dataset_fingerprint(data_path),
        "split": {
            "test_fraction": TEST_FRACTION,
            "random_state": SEED,
            "train_class_counts": train_counts,
            "test_class_counts": test_counts,
            "normalized_text_overlap": len(overlap),
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "feature_config": {
            "vectorizer": "TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)",
            "pipeline_leakage_safe": True,
        },
        "selected_model": chosen_name,
        "selection_rule": "Highest mean CV spam F1, then recall, then precision",
        "cv_settings": {"n_splits": CV_FOLDS, "shuffle": True, "random_state": SEED},
        "cross_validation": results,
        "operating_point": {
            "decision_rule": "Predict spam when its score is greater than 0.50; ties go to ham.",
            "spam_score_cutoff": DEFAULT_THRESHOLD,
            "oof_threshold_comparison": threshold_report,
        },
        "test": test_metrics,
    }
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, out / "model.joblib", compress=3)
    (out / "exploration.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    plot_exploration(data, out)
    plot_evaluation(results, chosen_name, test_metrics, out)
    make_error_report(X_test, y_test, predictions, spam_scores).to_csv(
        out / "misclassified_examples.csv", index=False, float_format="%.6f"
    )

    print(
        json.dumps(
            {
                "data_path": str(data_path),
                "selected_model": chosen_name,
                "metrics": test_metrics,
                "artifacts": str(out.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
