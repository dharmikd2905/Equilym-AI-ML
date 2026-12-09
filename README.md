# SMS Spam Detection — Technical Assessment Set D

Leakage-safe binary text classification of the UCI SMS Spam Collection using Python 3.10+ and scikit-learn.

## System requirements & installation

- **Python:** 3.10 or newer (verified on Python 3.13.6; standard CPU only, no GPU required).
- **Dependencies:** Pinned in `requirements.txt` (`pandas`, `scikit-learn`, `matplotlib`, `joblib`, `fastapi`, `uvicorn`).

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Dataset

The corpus is included as `SMSSpamCollection` from the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) ([archive zip](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip)), compiled by Almeida and Hidalgo (2011). Each line is formatted as `<label>\t<message>` with 5,574 raw English SMS records (`4,827` ham, `747` spam). Cite the UCI dataset when reusing this work.

Generated misclassification outputs mask URLs, email addresses, PO boxes, postcodes, phone/number sequences, currency amounts, and personal names appearing in held-out error examples.

## Exact commands to train, predict, test, and serve

```powershell
# 1. Train & evaluate (generates model, metrics, plots, and error analysis in artifacts/)
python train.py --data SMSSpamCollection --output-dir artifacts

# 2. Predict on one plain-text SMS (or from example_sms.txt)
python predict.py "Congratulations! You have won a prize. Reply now to claim your reward."
python predict.py --file example_sms.txt

# 3. Run automated tests (requires pytest)
python -m pytest -v

# 4. Optional bonus: launch FastAPI /predict service
uvicorn app:app --host 127.0.0.1 --port 8000
```

When the FastAPI server is running:
- **Interactive Web Dashboard & Documentation UI:** `http://127.0.0.1:8000/` (live classifier, CV/test metrics, confusion matrix, EDA figures, masked error analysis, and API/CLI reference)
- **OpenAPI / Swagger Docs & ReDoc:** `http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/redoc`
- **API Endpoints:** `GET /health`, `GET /api/report`, and `POST /predict` (e.g., `{"message":"Free entry in 2 a wkly comp to win FA Cup final tkts"}`). Non-string `message` values return HTTP 422 (`StrictStr` validation).

## Method and engineering decisions

- **EDA & label mapping:** Verified `ham` (negative/legitimate) and `spam` (positive/unsolicited) labels across all 5,574 rows. Found `0` empty/whitespace-only rows, `403` exact-text duplicates (`309` ham, `94` spam), and `12` additional whitespace/case-only near-duplicates (`0` conflicting-label rows).
- **Pre-split duplicate policy:** Before splitting, empty rows are dropped, any normalized text with conflicting labels is dropped in full, and rows are deduplicated using a whitespace- and case-normalized key (retaining the first raw message text). This removes `415` duplicate rows, leaving `5,159` unique messages (`4,517` ham / `87.6%`, `642` spam / `12.4%`) and guarantees neither exact nor casing/whitespace-near-duplicate messages cross the train/test split (verified via post-split assertion).
- **Message length findings:**
  1. **Ham is right-skewed:** Ham averages `70.9` characters vs. a median of `53.0` (`p25=34`, `p75=91`, `max=910`), driven by a long tail of conversational multi-sentence messages.
  2. **Spam is longer and left-skewed near the SMS limit:** Spam averages `137.5` characters vs. a median of `148.0` (`p25=131`, `p75=157`, `max=223`), roughly 2.8x longer by median than ham, as promotional/alert texts pack near the 160-character SMS ceiling while occasional short alerts pull the mean below the median.
- **Leakage-safe splitting & pipeline:** Applied an `80/20` stratified split (`random_state=42`). Inside each `Pipeline`, `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` is fit **only** on training folds during 5-fold `StratifiedKFold(shuffle=True, random_state=42)` and on `X_train` before final evaluation.
- **Model selection & operational trade-off:** Compared Dummy (`most_frequent`), Multinomial Naive Bayes (`alpha=0.3`), and class-weighted Logistic Regression (`C=3.0`, `class_weight="balanced"`). Models are selected by mean 5-fold CV **spam F1** (tie-broken by spam recall, then precision) because accuracy (`87.6%` majority baseline) masks minority-class failure.
  - **False positives (ham blocked):** Legitimate messages flagged as spam risk users missing important personal or banking messages.
  - **False negatives (spam allowed):** Spam messages missed reach the user's inbox as nuisance or phishing risk.
  - Logistic Regression balances both (`0.938` precision, `0.945` recall on test) without Naive Bayes's stricter `0.846` recall. Production systems can tune the probability threshold to match specific business costs.

## Results

Saved artifacts in `artifacts/`: `model.joblib`, `exploration.json`, `exploration.png`, `evaluation.png`, `metrics.json`, `cleaned_messages.csv`, and `misclassified_examples.csv`.

### 5-Fold Stratified Cross-Validation (Training Split)

| Model | CV Accuracy | CV Spam Precision | CV Spam Recall | CV Spam F1 |
| --- | ---: | ---: | ---: | ---: |
| Dummy (`most_frequent`) | 0.875 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Multinomial Naive Bayes (`alpha=0.3`) | 0.981 ± 0.005 | 1.000 ± 0.000 | 0.846 ± 0.043 | 0.916 ± 0.025 |
| **Logistic Regression (`balanced`, `C=3.0`)** | **0.986 ± 0.004** | **0.949 ± 0.019** | **0.936 ± 0.015** | **0.942 ± 0.016** |

### Held-Out Test Evaluation (Selected: Logistic Regression)

- **Accuracy:** `0.985` (`98.55%`)
- **Spam Precision:** `0.938`
- **Spam Recall:** `0.945`
- **Spam F1:** `0.942`
- **Confusion Matrix** (rows = actual `[ham, spam]`, columns = predicted `[ham, spam]`): `[[896, 8], [7, 121]]`
  - `8` ham false positives (false alarms, `0.9%` of ham)
  - `7` spam false negatives (missed spam, `5.5%` of spam)

![EDA plots](artifacts/exploration.png)
![Model comparison and confusion matrix](artifacts/evaluation.png)

### Representative Held-Out Misclassifications (Masked)

All 15 held-out errors (masked) are recorded in `artifacts/misclassified_examples.csv`. Three representative cases:

| Actual | Predicted | Masked Message | Why Misclassified |
| --- | --- | --- | --- |
| ham | spam | `"Sir, i am waiting for your call, once free please call me."` | Conversational ham using spam-associated tokens (`call`, `free`, `please call`). |
| ham | spam | `"Please protect yourself from e-threats. SIB never asks for sensitive information like Passwords,ATM/SMS PIN thru email. Never share your password with anybody."` | Legitimate security advisory sharing financial/credential vocabulary with phishing spam. |
| spam | ham | `Sorry I missed your call let's talk when you have the time. I'm on [PHONE/NUMBER]` | Conversational pretext ("missed your call") imitating ordinary ham phrasing rather than overt promotional text. |

## Inference behavior

`predict.py` caches the loaded `joblib` Pipeline (invalidating automatically if `model.joblib` changes) and returns `label` plus per-class `probabilities`:
- Raises `TypeError` for non-string input (`predict(123)`, `predict(None)`).
- Returns a documented safe default `{"label": "ham", "probabilities": {"ham": 1.0, "spam": 0.0}}` for empty or whitespace-only strings, as TF-IDF has no tokens to score.

## Special reasoning question

> **Why can fitting TF-IDF before train/test splitting inflate test performance even if the model never sees test labels?**

Fitting `TfidfVectorizer` on the combined dataset exposes the vectorizer to test-set texts before evaluation:
1. **Vocabulary leakage:** Tokens appearing only or predominantly in the test set enter the learned vocabulary (and pass `min_df` thresholds) instead of being treated as unseen out-of-vocabulary terms at test time.
2. **IDF statistic leakage:** Document-frequency counts from the test split shift IDF weights across the entire corpus, subtly adapting feature scaling to the test distribution.

Even without test labels, this breaks evaluation independence and can produce optimistically biased metrics. Placing `TfidfVectorizer` inside the `Pipeline` ensures vocabulary and IDF statistics are learned strictly from each training fold.

## Known limitations

- The UCI corpus is a relatively small, older English SMS dataset (2011); modern spam phrasing, URLs, and carrier patterns evolve over time.
- Linear TF-IDF models capture bag-of-n-gram statistics rather than deep conversational intent, causing edge errors on polite callback pretexts or legitimate banking/security advisories.
- Default `predict_proba` argmax (0.50 threshold) is used rather than a cost-calibrated threshold tailored to a specific carrier SLA.

## AI assistance disclosure

An AI assistant provided substantive help with code structuring, feature and plotting enhancements, test suite authoring, and documentation review. All code, cross-validation runs, held-out metrics, and tests were executed and verified locally.
