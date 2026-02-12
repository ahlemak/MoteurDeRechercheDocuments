"""Preparation et nettoyage du dataset pour la recherche."""
﻿import os
import pandas as pd

RAW_PRIMARY = "data/bbc_news.csv"
RAW_FALLBACK = "data/BBC news dataset.csv"
OUT_PATH = "data/processed.csv"


def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = " ".join(text.split())
    return text


def main():
    raw_path = RAW_PRIMARY if os.path.exists(RAW_PRIMARY) else RAW_FALLBACK
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Raw dataset not found: '{RAW_PRIMARY}' or '{RAW_FALLBACK}'."
        )

    try:
        df = pd.read_csv(raw_path, encoding="utf-8", on_bad_lines="skip")
    except UnicodeDecodeError:
        df = pd.read_csv(raw_path, encoding="latin-1", on_bad_lines="skip")

    # drop useless index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # keep needed columns
    if "description" not in df.columns or "tags" not in df.columns:
        raise ValueError("Expected columns 'description' and 'tags' not found.")
    df = df[["description", "tags"]].copy()

    # rename for clarity
    df = df.rename(columns={"description": "text"})

    # clean text
    df["text"] = df["text"].apply(basic_clean)

    # remove empty texts just in case
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    # drop duplicates (same article repeated)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # create doc_id
    df.insert(0, "doc_id", range(len(df)))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8")

    print("Saved:", OUT_PATH)
    print("Docs:", len(df))
    print("Columns:", list(df.columns))
    print(df.head(2))


if __name__ == "__main__":
    main()
