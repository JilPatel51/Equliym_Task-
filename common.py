"""Shared helpers: data loading, cleaning policy, masking."""
import csv
import re
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "SMSSpamCollection"
LABEL_MAP = {"ham": 0, "spam": 1}


def load_raw(path=DATA_PATH):
    """Tab-delimited file, no header. QUOTE_NONE because SMS texts contain quotes."""
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"],
                     quoting=csv.QUOTE_NONE, encoding="utf-8", keep_default_na=False)
    return df


def clean(df):
    """Policy: drop empty/whitespace-only texts, then drop exact duplicate texts
    (keep first). Done BEFORE splitting so identical messages can never sit in
    both train and test. Returns (clean_df, report_dict)."""
    report = {"raw_rows": len(df)}
    df = df.copy()
    assert set(df["label"].unique()) <= set(LABEL_MAP), "unexpected labels"
    df["text"] = df["text"].astype(str).str.strip()
    empty = df["text"].eq("")
    report["empty_rows"] = int(empty.sum())
    df = df[~empty]
    # duplicates with conflicting labels would be ambiguous -> report them
    conflict = df.groupby("text")["label"].nunique()
    report["duplicate_texts_with_conflicting_labels"] = int((conflict > 1).sum())
    report["exact_duplicate_rows_removed"] = int(df.duplicated(subset="text").sum())
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    df["y"] = df["label"].map(LABEL_MAP)
    report["clean_rows"] = len(df)
    return df, report


_PHONE = re.compile(r"\b\d{5,}\b")
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_EMAIL = re.compile(r"\S+@\S+\.\S+")


def mask_sensitive(text):
    """Mask phone numbers / long digit runs, URLs and e-mails for display."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _URL.sub("[URL]", text)
    return _PHONE.sub("[NUMBER]", text)
