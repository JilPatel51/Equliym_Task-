"""Train, cross-validate, evaluate and serialize the SMS spam pipeline.
Run:  python train.py
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, classification_report)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from common import load_raw, clean, mask_sensitive

warnings.filterwarnings("ignore")
SEED = 42
FIG = "figures"

# ---------------------------------------------------------------- Task 1: EDA
raw = load_raw()
print("Raw shape:", raw.shape)
print("Label mapping check: ham->0, spam->1; labels found:", sorted(raw.label.unique()))
df, report = clean(raw)
print("Cleaning report:", report)

raw_counts = raw.label.value_counts()
df["n_chars"] = df.text.str.len()
df["n_words"] = df.text.str.split().str.len()
stats = df.groupby("label")["n_chars"].agg(["count", "mean", "median", "std"]).round(2)
print("\nMessage length (characters) by class (after cleaning):\n", stats)
word_stats = df.groupby("label")["n_words"].agg(["mean", "median"]).round(2)
print(word_stats)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
raw_counts.plot.bar(ax=ax[0], color=["#4c72b0", "#c44e52"]); ax[0].set_title("Class balance (raw)")
df.label.value_counts().plot.bar(ax=ax[1], color=["#4c72b0", "#c44e52"]); ax[1].set_title("Class balance (after de-dup)")
for a in ax:
    a.set_xlabel(""); a.tick_params(axis="x", rotation=0)
    for p in a.patches:
        a.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
plt.tight_layout(); plt.savefig(f"{FIG}/class_balance.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for lab, col in [("ham", "#4c72b0"), ("spam", "#c44e52")]:
    ax[0].hist(df.loc[df.label == lab, "n_chars"], bins=40, alpha=.6, label=lab, color=col, density=True)
ax[0].set_xlabel("characters"); ax[0].set_title("Message length distribution"); ax[0].legend()
df.boxplot(column="n_chars", by="label", ax=ax[1]); ax[1].set_title("Length by class"); plt.suptitle("")
ax[1].set_ylabel("characters")
plt.tight_layout(); plt.savefig(f"{FIG}/length_distribution.png", dpi=130); plt.close()

# ---------------------------------------------------- Task 2: split (post-dedup)
X_train, X_test, y_train, y_test = train_test_split(
    df.text, df.y, test_size=0.20, stratify=df.y, random_state=SEED)
assert not set(X_train) & set(X_test), "train/test text overlap!"
print(f"\nTrain {len(X_train)} (spam {y_train.mean():.3%}) | Test {len(X_test)} (spam {y_test.mean():.3%})")


def make_pipe(clf):
    # TF-IDF lives INSIDE the pipeline -> refit on each CV training fold only.
    return Pipeline([("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                               min_df=2, sublinear_tf=True)),
                     ("clf", clf)])


models = {
    "Dummy (most_frequent)": make_pipe(DummyClassifier(strategy="most_frequent")),
    "Multinomial NB": make_pipe(MultinomialNB(alpha=0.1)),
    "Logistic Regression": make_pipe(LogisticRegression(C=10, class_weight="balanced",
                                                       max_iter=2000, random_state=SEED)),
}

# ------------------------------------------------ Task 3: 5-fold stratified CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"accuracy": "accuracy", "precision_spam": "precision",
           "recall_spam": "recall", "f1_spam": "f1"}
cv_rows = []
for name, pipe in models.items():
    r = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    row = {"model": name}
    for k in scoring:
        row[k + "_mean"] = r[f"test_{k}"].mean()
        row[k + "_std"] = r[f"test_{k}"].std()
    cv_rows.append(row)
cv_df = pd.DataFrame(cv_rows).round(4)
print("\n5-fold CV results (training data only):\n", cv_df.to_string(index=False))
cv_df.to_csv("outputs/cv_results.csv", index=False)

best_name = (cv_df[cv_df.model != "Dummy (most_frequent)"]
             .sort_values("f1_spam_mean", ascending=False).iloc[0]["model"])
print("\nSelected model (best CV spam-F1):", best_name)

# ------------------------------------------------- Task 4: held-out evaluation
test_rows, preds = [], {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    p = pipe.predict(X_test); preds[name] = p
    tn, fp, fn, tp = confusion_matrix(y_test, p, labels=[0, 1]).ravel()
    test_rows.append({"model": name, "accuracy": accuracy_score(y_test, p),
                      "precision_spam": precision_score(y_test, p, zero_division=0),
                      "recall_spam": recall_score(y_test, p), "f1_spam": f1_score(y_test, p),
                      "TN": tn, "FP": fp, "FN": fn, "TP": tp})
test_df = pd.DataFrame(test_rows).round(4)
print("\nHeld-out TEST results (all models):\n", test_df.to_string(index=False))
test_df.to_csv("outputs/test_results.csv", index=False)

final = models[best_name]
yp = preds[best_name]
proba = final.predict_proba(X_test)[:, 1]
print("\nFinal model classification report:\n",
      classification_report(y_test, yp, target_names=["ham", "spam"], digits=4))
cm = confusion_matrix(y_test, yp, labels=[0, 1])
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["ham", "spam"]); ax.set_yticks([0, 1], ["ham", "spam"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix\n{best_name}")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrix.png", dpi=130); plt.close()

# Threshold trade-off (operational): precision/recall vs decision threshold
from sklearn.metrics import precision_recall_curve
pr, rc, th = precision_recall_curve(y_test, proba)
plt.figure(figsize=(5.5, 4)); plt.plot(th, pr[:-1], label="precision"); plt.plot(th, rc[:-1], label="recall")
plt.xlabel("spam-probability threshold"); plt.legend(); plt.title("Precision/recall trade-off")
plt.tight_layout(); plt.savefig(f"{FIG}/threshold_tradeoff.png", dpi=130); plt.close()

# Misclassified examples (masked)
err = pd.DataFrame({"text": X_test.values, "actual": y_test.values, "pred": yp, "p_spam": proba})
fp_df = err[(err.actual == 0) & (err.pred == 1)].sort_values("p_spam", ascending=False)
fn_df = err[(err.actual == 1) & (err.pred == 0)].sort_values("p_spam")
for title, d in [("FALSE POSITIVES (ham blocked)", fp_df), ("FALSE NEGATIVES (spam allowed)", fn_df)]:
    print(f"\n=== {title}: {len(d)} ===")
    for _, r in d.head(5).iterrows():
        print(f"  p(spam)={r.p_spam:.3f} | {mask_sensitive(r.text)[:200]}")
out = pd.concat([fp_df.assign(error_type="false_positive"), fn_df.assign(error_type="false_negative")])
out["text"] = out["text"].map(mask_sensitive)
out.to_csv("outputs/misclassified_examples.csv", index=False)

# Top features (interpretability)
if best_name == "Logistic Regression":
    names = final.named_steps["tfidf"].get_feature_names_out()
    coef = final.named_steps["clf"].coef_[0]
    top = np.argsort(coef)[::-1][:15]
    print("\nTop spam-indicating terms:", [names[i] for i in top])

# ------------------------------------------- Task 5: refit selected on TRAIN, save
joblib.dump(final, "model.joblib")
with open("outputs/metrics.json", "w") as f:
    json.dump({"cleaning_report": report, "selected_model": best_name,
               "cv": cv_df.to_dict("records"), "test": test_df.to_dict("records")}, f, indent=2, default=float)
print("\nSaved model.joblib, figures/, outputs/")
