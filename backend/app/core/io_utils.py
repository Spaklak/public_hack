from __future__ import annotations

import io

import pandas as pd

from app.config import MAX_ROWS


def read_csv_bytes(data: bytes, delimiter: str | None = None, encoding: str = "utf-8") -> pd.DataFrame:
    buf = io.BytesIO(data)
    read_kwargs: dict = {"encoding": encoding}
    if delimiter:
        read_kwargs["sep"] = delimiter
    else:
        read_kwargs["sep"] = None
        read_kwargs["engine"] = "python"

    df = pd.read_csv(buf, **read_kwargs)

    if len(df) > MAX_ROWS:
        df = df.iloc[:MAX_ROWS].copy()
        df.attrs["truncated"] = True
        df.attrs["original_rows"] = MAX_ROWS

    return df


def save_parquet(df: pd.DataFrame, path: str) -> None:
    df.to_parquet(path, engine="pyarrow", index=False)


def load_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")
