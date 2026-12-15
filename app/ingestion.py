from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import pandas as pd

ALIASES = {
    "urn": ("urn", "rrn", "transaction_id", "reference", "txnref", "unique_reference"),
    "amount": ("amount", "txn_amount", "transaction_amount", "value", "settled_amount", "gross_amount"),
    "fee": ("fee", "fees", "processing_fee", "commission"),
    "timestamp": ("timestamp", "date", "datetime", "posting_date", "settlement_date", "created_at", "value_date"),
    "status": ("status", "txn_status", "transaction_status", "posting_status"),
    "channel": ("channel", "bank", "branch", "merchant_channel", "source_channel"),
    "description": ("description", "details", "narrative", "remittance", "memo"),
}

def canonical_column(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    for canonical, aliases in ALIASES.items():
        if normalized in aliases:
            return canonical
    return normalized

def read_file(filename: str, content: bytes) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(BytesIO(content))
        except Exception:
            return pd.read_csv(BytesIO(content), sep=";", on_bad_lines="skip")
    if suffix in (".txt", ".dat"):
        return pd.read_csv(BytesIO(content), sep="|", on_bad_lines="skip")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(BytesIO(content))
    if suffix == ".parquet":
        return pd.read_parquet(BytesIO(content))
    raise ValueError("Unsupported file format. Use CSV, TXT, XLS/XLSX, or Parquet.")

def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [canonical_column(c) for c in df.columns]

    if "urn" not in df.columns and "description" in df.columns:
        df["urn"] = df["description"].astype(str).str.extract(r"(?:URN|RRN)?[- ]*(\d{12,16})", expand=False)

    if "urn" in df.columns:
        df["urn"] = df["urn"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    else:
        df["urn"] = ""

    minor_units = False
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        sample = df["amount"].dropna().abs()
        minor_units = bool(len(sample) and sample.median() >= 1000)
        if minor_units:
            df["amount"] = df["amount"] / 100
    else:
        df["amount"] = None

    if "fee" in df.columns:
        df["fee"] = pd.to_numeric(df["fee"], errors="coerce")
        if minor_units:
            df["fee"] = df["fee"] / 100
        df["fee"] = df["fee"].where(df["fee"].notna(), None).astype(object)
    else:
        df["fee"] = None

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.NaT

    for col in ("status", "channel", "description"):
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].fillna("").astype(str)

    df = df.drop_duplicates()
    df["row_number"] = range(1, len(df) + 1)
    return df

def schema_discovery(df: pd.DataFrame) -> dict:
    return {
        "row_count": len(df),
        "columns": list(df.columns),
        "canonical_fields": {c: int(df[c].notna().sum()) for c in df.columns},
        "missing_urn_count": int(df["urn"].eq("").sum()),
        "invalid_amount_count": int(df["amount"].isna().sum()),
    }
