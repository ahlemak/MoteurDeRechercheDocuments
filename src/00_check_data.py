"""Verification rapide du dataset brut (sanity check)."""
import os
import pandas as pd

# prefer canonical name if you later rename the file
primary_path = "data/bbc_news.csv"
fallback_path = "data/BBC news dataset.csv"

csv_path = primary_path if os.path.exists(primary_path) else fallback_path

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"CSV not found at '{primary_path}' or '{fallback_path}'.")

df = pd.read_csv(csv_path, encoding="latin-1", on_bad_lines="skip")
print("Rows:", len(df))
print("Columns:", list(df.columns))

# adapt if your column names differ
text_col = "description"
tag_col = "tags"

print("Missing text:", df[text_col].isna().sum())
print(df[[tag_col, text_col]].head(3))
print("Avg length:", df[text_col].astype(str).str.len().mean())
