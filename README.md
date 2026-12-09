# SMS Spam Detection · Assessment Set D

A leakage-safe TF-IDF classifier for the UCI SMS Spam Collection, with a reproducible evaluation, a one-SMS CLI, and an optional FastAPI dashboard. The selected model achieved **98.55% accuracy and 0.942 spam F1** on 1,032 held-out messages: **8 false alarms and 7 missed spam messages**.

## Run it

Python 3.10–3.13 is supported by the pinned packages; no GPU or data download is required for this checkout. Run these commands from the repository root.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe predict.py --file example_sms.txt
.venv\Scripts\python.exe train.py --data SMSSpamCollection --output-dir artifacts
```

On macOS/Linux, create the environment with `python3 -m venv .venv` and replace `.venv\Scripts\python.exe` with `.venv/bin/python`. With the environment activated, predict from a single string with `python predict.py "Hey, are we still meeting for lunch at 1pm?"`. The committed joblib file includes both the fitted TF-IDF and classifier, so prediction can run before retraining. Load only model artifacts you trust.

**Tests:** install `requirements-dev.txt` and run `python -m pytest -q`. The tests train again in a temporary directory, compare the regenerated scores and model predictions with the committed artifacts, and exercise the CLI and API. [Verify assignment](.github/workflows/verify.yml) runs the suite on Python 3.10 and 3.13 in GitHub Actions.

**FastAPI bonus:** run `python -m uvicorn app:app --host 127.0.0.1 --port 8000`, then open `http://127.0.0.1:8000/` for the dashboard or `http://127.0.0.1:8000/docs` for Swagger. To call it from PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body '{"message":"Congratulations! Reply now to claim your prize."}'
```

CLI and API both use the same serialized pipeline and return `label` plus per-class `probabilities`. A blank or whitespace-only string returns a `ham` fallback with `{ "ham": 1.0, "spam": 0.0 }` and an explanatory `note`; this is not a model score. Python rejects non-strings with `TypeError`, and the API returns HTTP `422`. A missing model yields a clear CLI error or HTTP `503` for non-blank input.

## Dataset, exploration, and split

The bundled `SMSSpamCollection` is the canonical labeled TSV from the [official UCI archive](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip). Citation: Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84). UCI Machine Learning Repository. The [original dataset README](readme) is included. The LF-normalized source hash is recorded in [`artifacts/metrics.json`](artifacts/metrics.json).

- **Labels and cleaning:** `ham` is the negative, legitimate class; `spam` is positive. The 5,574 records contained 4,827 ham, 747 spam, and no empty or whitespace-only texts. We found 403 exact repeat rows (309 ham, 94 spam) and 12 further case/whitespace repeats. The policy drops blank messages and all copies of conflicting-label texts (zero here), then keeps the first raw copy for each case/whitespace-normalized key.
- **Balance and length:** The cleaned dataset has 5,159 messages (4,517 ham, 642 spam). Ham has a mean length of **70.9** versus a median of **53** characters; the long tail reaches 910. Spam is substantially longer by median (**148** characters, about 2.8× ham) but its mean is lower than its median (**137.5**); shorter spam texts pull it down, while the middle half lies between 131 and 157 characters.
- **Split before fitting:** Stratified 80/20, `random_state=42`. Train: 4,127 (3,613 ham, 514 spam). Test: 1,032 (904 ham, 128 spam). The code checks there is no overlap in normalized texts. The normalization key is used only for deduplication; the model receives the original message text.

![Cleaned class balance and message length distributions](artifacts/exploration.png)

## Training-only model selection

Each baseline uses the same `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` inside a scikit-learn `Pipeline`. The vectorizer is fitted independently in each of five stratified folds (`shuffle=True, random_state=42`). Scores below are fold mean ± sample standard deviation. Models are ranked by mean spam F1, then recall, then precision. Refit the winner on all training data before evaluating it on the test set.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
| --- | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.875 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Multinomial NB (`alpha=0.3`) | 0.981 ± 0.005 | 1.000 ± 0.000 | 0.846 ± 0.043 | 0.916 ± 0.025 |
| **Logistic Regression** (`balanced`, `C=3.0`) | **0.986 ± 0.004** | **0.949 ± 0.019** | **0.936 ± 0.015** | **0.942 ± 0.016** |

The dummy never catches spam despite 87.5% CV accuracy. Naive Bayes emitted no false alarms in these folds but missed more spam. Logistic Regression caught about nine more spam messages per 100 actual spam messages in CV, with a modest loss of precision.

### Operating point: false alarms vs. missed spam

The default flags spam when its model score is **above 0.50**. To quantify alternatives without using the holdout, predict each training SMS with a pipeline fitted on the other four folds. Pooled counts and rates for the selected configuration:

| Spam score cutoff | False alarms / 3,613 ham | Missed spam / 514 spam | Spam recall |
| ---: | ---: | ---: | ---: |
| 0.30 | 103 (2.85%) | 24 | 95.33% |
| **0.50 (default)** | **26 (0.72%)** | **33** | **93.58%** |
| 0.70 | 11 (0.30%) | 60 | 88.33% |

Using 0.30 catches 9 additional spam messages and flags 77 additional legitimate messages. Using 0.70 spares 15 legitimate flags but lets 27 more spam messages through. For this demonstration, keep 0.50 as a review flag, not an irreversible delete rule. The alternative cutoffs were not evaluated on the test set. Out-of-fold scores for the selected model are descriptive, not an independent performance estimate.

## Held-out evaluation and errors

**Accuracy 98.55% · Spam precision 93.80% · Spam recall 94.53% · Spam F1 0.9416.** The confusion matrix is `[[896, 8], [7, 121]]` in actual/predicted `[ham, spam]` order. A false positive hides legitimate text if flags are blocked (8/904 ham, 0.88%); a false negative lets potential scams or promotions reach the inbox (7/128 spam, 5.47%).

![Cross-validation scores and held-out confusion matrix](artifacts/evaluation.png)

Three representative held-out errors; scores are from the originals and shown to three decimals:

1. **Ham → spam (0.612):** “Sir, i am waiting for your call, once free please call me.” The learned `call`, `free`, and `please call` features pushed the logit toward spam, despite the ordinary callback context.
2. **Ham → spam (0.638):** “Please protect yourself from e-threats. [ORGANIZATION] never asks for sensitive information like Passwords,ATM/SMS PIN thru email.” This legitimate warning shares vocabulary with spam; `sms`, `your`, and `information` pushed the score upward.
3. **Spam → ham (0.155):** “Sorry I missed your call let's talk when you have the time. I'm on [PHONE/NUMBER]”. The callback pretext sounds conversational. The model reacted to words such as `call`, but the overall score stayed well below 0.50.

[`artifacts/misclassified_examples.csv`](artifacts/misclassified_examples.csv) has all 15 errors, with structured identifiers and known personal names masked. The heuristic is not a general-purpose anonymizer. The run emits no second raw-text copy of the dataset. [`artifacts/exploration.json`](artifacts/exploration.json) and [`artifacts/metrics.json`](artifacts/metrics.json) hold exact figures, split metadata, and the threshold comparison.

## Why fitting TF-IDF before splitting is leakage

TF-IDF learns from documents, not labels. With `min_df=2`, a term that appears in one training SMS and one held-out SMS would be retained by a vectorizer fit on both, although it should be dropped by a training-only fit. Held-out documents also change the document-frequency and corpus-size terms in IDF, altering the scaling of shared words. The classifier then trains on features already influenced by the holdout; this can inflate metrics, although it does not necessarily do so. Putting the vectorizer inside the [scikit-learn pipeline](https://scikit-learn.org/1.6/common_pitfalls.html#data-leakage) confines fitting to each training fold and the final training split.

## Limitations

This is an older, predominantly English dataset. Exact and case/whitespace deduplication do not catch paraphrases or entire campaigns, and the random holdout does not measure future-message, sender, or cross-language generalization. Class weighting and the absence of a calibration step mean the reported `predict_proba` values are model scores, not verified real-world probabilities. Validate on newer data with realistic spam prevalence before choosing a cutoff for automatic filtering.

## AI assistance disclosure

The original repository disclosed substantive AI assistance. This revision also used Grok Build to audit the rubric, modify the training and inference code, add the training-only cutoff analysis and verification tests, update the dashboard and documentation, and run training and tests. The reported results are generated by the committed code.
