<<<<<<< HEAD
# SMS Spam Detection (Set D) – TF-IDF + Naive Bayes / Logistic Regression

Binary NLP classifier that labels an SMS as **spam** or **ham**.

## 1. System requirements
- Python 3.10+ (tested 3.12), no GPU. ~1 minute to train on a laptop.
- Libraries: see `requirements.txt` (scikit-learn, pandas, numpy, matplotlib, joblib; fastapi/uvicorn only for the optional API).

## 2. Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run
```bash
python train.py                                   # EDA, CV, evaluation, saves model.joblib + figures/ + outputs/
python predict.py "Free entry! Text WIN to 80086 to claim your prize"     # new prediction
python predict.py --file example_input.txt        # prediction from a file
```
Example output:
```json
{"label": "spam", "probability_ham": 0.0, "probability_spam": 1.0}
```
Empty strings and non-string input return a clear error (exit code 1).

### Predict from `example_input.txt`

Open `example_input.txt` and put **one SMS message** in it. Do not add a `ham` or `spam` label; the model predicts the label. Run this command from the project folder:
```powershell
python predict.py --file example_input.txt
```
The script reads the file's contents as one message and prints one JSON result with the predicted label and ham/spam probabilities. Replace the message in the file and run the command again to test another SMS. If you put multiple messages in the file, they will currently be treated as one combined message.

### Start and test the Web UI + API

1. Open a PowerShell terminal in the project folder (the folder containing `app.py`).
2. Start the server using the project's virtual environment:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --reload
   ```
   Keep this terminal open. Wait until it displays `Uvicorn running on http://127.0.0.1:8000`.
3. Open **http://127.0.0.1:8000/** in your browser. Click one of the sample-message buttons or type an SMS, then click **Check message**. The page displays the ham/spam result and probabilities.
4. To test the API directly, open **http://127.0.0.1:8000/docs**, expand `POST /predict`, click **Try it out**, enter `{"text":"see you at 5"}`, then click **Execute**.

If the browser shows `ERR_CONNECTION_REFUSED`, the server is not running: return to the terminal, start it with the command above, and leave it open while testing. If startup reports that `model.joblib` is missing, run `python train.py` from the project folder, then start the server again. Press **Ctrl+C** in the terminal to stop the server.

## 4. Dataset
UCI SMS Spam Collection (https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 5,574 messages, tab-separated `label<TAB>text`. Place the file at `data/SMSSpamCollection`.

## 5. Decisions
| Topic | Decision | Why |
|---|---|---|
| Label mapping | ham=0, spam=1 (asserted) | spam is the positive/minority class for P/R/F1 |
| Empty texts | 0 found; policy = drop | nothing to classify |
| Exact duplicates | **414 removed (keep first), done BEFORE splitting**; 0 had conflicting labels | stops identical messages appearing in train and test (checked with an assert) |
| Rows after cleaning | 5,160 (4,518 ham / 642 spam, 12.4 % spam) | |
| Split | 80/20 stratified, `random_state=42` -> 4,128 train / 1,032 test | per brief |
| Features | `TfidfVectorizer` (unigrams+bigrams, min_df=2, sublinear_tf) **inside a Pipeline** | vocabulary + IDF learned from the training data only (refit inside each CV fold) |
| CV | `StratifiedKFold(5, shuffle=True, random_state=42)` on the training set only | test set untouched until the end |
| Model choice | picked by **CV spam-F1**, never by test score | avoids tuning on the test set |

## 6. EDA findings
- Class imbalance: ~87.6 % ham vs 12.4 % spam, so accuracy alone is misleading (a dummy model gets 87.6 %).
- Spam is much longer: mean 137 vs 71 characters, median 148 vs 53 (ham mean is pulled above its median by a long right tail; spam lengths are tightly clustered around ~150 chars, std 30 vs 57). Spammers use full-length ads with calls-to-action and numbers; real chat is short and informal.
- Figures: `figures/class_balance.png`, `figures/length_distribution.png`.

## 7. Cross-validation results (training data, mean over 5 folds)
| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| Dummy (most_frequent) | 0.8755 | 0.000 | 0.000 | 0.000 |
| **Multinomial NB** | 0.9852 | 0.987 | 0.893 | **0.9376** |
| Logistic Regression (balanced) | 0.9843 | 0.944 | 0.928 | 0.9361 |

## 8. Final held-out test metrics (Multinomial NB, selected model)
| Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|
| 0.9845 | 0.9746 | 0.8984 | 0.9350 |

Confusion matrix (rows = actual): ham -> 901 correct, **3 false positives**; spam -> **13 false negatives**, 115 caught. Figure: `figures/confusion_matrix.png`.
For comparison, Logistic Regression on test: acc 0.9864, P 0.9453, R 0.9453, F1 0.9453 (7 FP, 7 FN) – full table in `outputs/test_results.csv`.

## 9. Error analysis
- **False positives (ham blocked)**: only 3, short ham messages that contain promo-sounding words ("Nokia phone is lovly..", "Unlimited texts. Limited minutes."). A bag-of-words model has no real understanding of context.
- **False negatives (spam allowed)**: 13, mostly spam that *looks like personal chat* ("Sorry I missed your call let's talk... I'm on [NUMBER]"), or adult/dating spam with unusual spelling that was rare in training. Masked examples: `outputs/misclassified_examples.csv` (phone numbers, URLs, e-mails masked).

## 10. Model selection & trade-off
CV F1 of NB and LR is a statistical tie (0.9376 vs 0.9361, std ~0.02), so I chose using the operational cost: **blocking a genuine message (false positive) is worse for users than letting some spam through**, so high spam precision matters most. NB has the highest precision (CV 0.987, only 3 false alarms on test) at the cost of recall (~0.90). If a deployment wants to catch more spam, use Logistic Regression or lower the NB threshold (`figures/threshold_tradeoff.png`) – this trades more false alarms for fewer missed spam.

## 11. Why fitting TF-IDF before the split inflates test scores
Even without labels, TF-IDF learns from the data: vocabulary (which words/bigrams exist, `min_df` filtering) and IDF weights (document frequencies). If fitted on all data, test messages influence the vocabulary and term weights: words that appear only in the test set get features/weights, and the feature space is tuned to the test distribution. This is **data leakage** (information from the test set flows into training), so the test set is no longer "unseen" and the score is optimistic and will not hold up on truly new SMS. With a Pipeline, `fit` only sees training data, and `transform` applies that frozen vocabulary/IDF to test data (and to each CV validation fold).

## 12. Known limitations
- Small, old (2012-era, UK/Singapore) dataset; modern spam (links, phishing, other languages) is under-represented.
- Bag-of-words ignores context/word order beyond bigrams; obfuscated spelling is missed.
- Test set has only 128 spam messages, so metrics have wide confidence intervals (one message changes recall by ~0.8 pt).
- Hyper-parameters were only lightly set (not exhaustively tuned); no threshold tuning in the saved model (default 0.5).
- Exact-duplicate removal keeps the first copy; near-duplicates (e.g. same spam with a different phone number) can still cross the split.

## 13. Files
`train.py`, `predict.py`, `common.py`, `app.py` + `index.html` (bonus web UI/API), `model.joblib`, `requirements.txt`, `example_input.txt`, `figures/`, `outputs/`.

## 14. Integrity / AI-assistance disclosure
Substantial AI assistance (Claude) was used to draft the code and README structure; I reviewed, ran and understand every part. Dataset: UCI SMS Spam Collection.
=======
# Equliym_Task-
>>>>>>> 250621f9bcfba8e784c81b3faaf90a08b133854f
