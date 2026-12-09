"""Predict spam/ham for ONE SMS.
Usage:
    python predict.py "Congratulations! You won a free prize, call now"
    python predict.py --file example_input.txt
    echo "see you at 5" | python predict.py
"""
import argparse
import json
import sys
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).parent / "model.joblib"
LABELS = ["ham", "spam"]


def predict_sms(text, model):
    if not isinstance(text, str):
        raise TypeError(f"Input must be a string, got {type(text).__name__}.")
    text = text.strip()
    if not text:
        raise ValueError("Input message is empty.")
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    p = {LABELS[int(c)]: float(proba[i]) for i, c in enumerate(classes)}
    label = max(p, key=p.get)
    return {"label": label, "probability_ham": round(p["ham"], 4),
            "probability_spam": round(p["spam"], 4)}


def main():
    ap = argparse.ArgumentParser(description="SMS spam/ham predictor")
    ap.add_argument("text", nargs="?", help="SMS text (quote it)")
    ap.add_argument("--file", help="read the SMS from a text file")
    a = ap.parse_args()
    if a.file:
        text = Path(a.file).read_text(encoding="utf-8")
    elif a.text is not None:
        text = a.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        ap.error("provide the SMS text, --file, or pipe it via stdin")
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Error: {MODEL_PATH.name} not found. Run `python train.py` first.", file=sys.stderr)
        sys.exit(2)
    try:
        print(json.dumps(predict_sms(text, model), indent=2))
    except (TypeError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
