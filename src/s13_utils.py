"""Helpers for S13 (SQLite exercise): schema, database build, SQL-vs-pandas equality check (D31, REVIEW #23).

The database is a copy of the processed data for SQL practice. Nothing from it enters a model or S14.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils import parse_amenities

HOST_COLS = ["host_since", "host_location", "host_response_time", "host_response_rate", "host_acceptance_rate",
             "host_is_superhost", "host_total_listings_count", "host_has_profile_pic", "host_identity_verified"]
LISTING_COLS = ["name", "latitude", "longitude", "property_type", "room_type", "accommodates", "bedrooms", "price",
                "minimum_nights", "maximum_nights", "review_scores_rating", "review_scores_accuracy",
                "review_scores_cleanliness", "review_scores_checkin", "review_scores_communication",
                "review_scores_location", "review_scores_value", "instant_bookable"]

SCHEMA = """
CREATE TABLE hosts (
    host_id                   INTEGER PRIMARY KEY,
    host_since                TEXT,               -- ISO date 'YYYY-MM-DD'
    host_location             TEXT,
    host_response_time        TEXT,
    host_response_rate        REAL CHECK (host_response_rate BETWEEN 0 AND 1),
    host_acceptance_rate      REAL CHECK (host_acceptance_rate BETWEEN 0 AND 1),
    host_is_superhost         INTEGER CHECK (host_is_superhost IN (0, 1)),      -- SQLite has no boolean type
    host_total_listings_count REAL,
    host_has_profile_pic      INTEGER CHECK (host_has_profile_pic IN (0, 1)),
    host_identity_verified    INTEGER CHECK (host_identity_verified IN (0, 1))
);
CREATE TABLE neighbourhoods (
    neighbourhood_id INTEGER PRIMARY KEY,
    neighbourhood    TEXT NOT NULL UNIQUE,
    borough          TEXT NOT NULL
);
CREATE TABLE listings (
    listing_id       INTEGER PRIMARY KEY,
    host_id          INTEGER NOT NULL REFERENCES hosts (host_id),
    neighbourhood_id INTEGER NOT NULL REFERENCES neighbourhoods (neighbourhood_id),
    name             TEXT,
    latitude         REAL NOT NULL,
    longitude        REAL NOT NULL,
    property_type    TEXT NOT NULL,
    room_type        TEXT NOT NULL,
    accommodates     INTEGER NOT NULL CHECK (accommodates >= 0),
    bedrooms         REAL,
    price            INTEGER NOT NULL CHECK (price >= 0),                       -- 0 = invalid price, kept on purpose
    minimum_nights   INTEGER NOT NULL,
    maximum_nights   INTEGER NOT NULL,
    review_scores_rating REAL, review_scores_accuracy REAL, review_scores_cleanliness REAL, review_scores_checkin REAL,
    review_scores_communication REAL, review_scores_location REAL, review_scores_value REAL,
    instant_bookable INTEGER NOT NULL CHECK (instant_bookable IN (0, 1))
);
CREATE TABLE amenities (
    amenity_id INTEGER PRIMARY KEY,
    amenity    TEXT NOT NULL UNIQUE
);
CREATE TABLE listing_amenities (                  -- many-to-many: one row per listing and amenity
    listing_id INTEGER NOT NULL REFERENCES listings (listing_id),
    amenity_id INTEGER NOT NULL REFERENCES amenities (amenity_id),
    PRIMARY KEY (listing_id, amenity_id)
) WITHOUT ROWID;
CREATE TABLE reviews (                            -- New York only; reviewer_id is personal and not needed
    review_id  INTEGER PRIMARY KEY,
    listing_id INTEGER NOT NULL REFERENCES listings (listing_id),
    date       TEXT NOT NULL
);
"""


def to_sql_values(df: pd.DataFrame) -> list:
    """Rows as plain Python values: dates -> ISO text, booleans -> 0/1, any missing value -> None (SQL NULL)."""
    cols = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            s = s.dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_bool_dtype(s):
            s = s.astype("Int64")
        missing = s.isna().to_numpy()
        cols.append([None if m else (v.item() if isinstance(v, np.generic) else v)
                     for v, m in zip(s.astype(object).tolist(), missing)])
    return list(zip(*cols))


def split_tables(df: pd.DataFrame, reviews: pd.DataFrame) -> dict:
    """Split the flat listing table into the six tables of the schema (deterministic ids, sorted by key)."""
    per_host = df.groupby("host_id")[HOST_COLS].nunique(dropna=False).max()
    if (per_host > 1).any():
        raise ValueError(f"host attributes differ within a host: {per_host[per_host > 1].index.tolist()}")
    hosts = df[["host_id"] + HOST_COLS].drop_duplicates("host_id").sort_values("host_id")
    nbh = (df[["neighbourhood", "district"]].astype(str).drop_duplicates()
             .sort_values("neighbourhood").rename(columns={"district": "borough"}).reset_index(drop=True))
    nbh.insert(0, "neighbourhood_id", nbh.index + 1)
    ids = dict(zip(nbh["neighbourhood"], nbh["neighbourhood_id"]))
    listings = df[["listing_id", "host_id"] + LISTING_COLS].copy()
    listings.insert(2, "neighbourhood_id", df["neighbourhood"].astype(str).map(ids).astype("int64"))
    pairs = (df[["listing_id"]].assign(amenity=[sorted(set(parse_amenities(a))) for a in df["amenities"]])
               .explode("amenity").dropna(subset=["amenity"]))
    names = pd.DataFrame({"amenity": sorted(pairs["amenity"].unique())})
    names.insert(0, "amenity_id", names.index + 1)
    pairs["amenity_id"] = pairs["amenity"].map(dict(zip(names["amenity"], names["amenity_id"]))).astype("int64")
    ny = reviews.loc[reviews["listing_id"].isin(df["listing_id"]), ["review_id", "listing_id", "date"]]
    return {"hosts": hosts, "neighbourhoods": nbh, "listings": listings.sort_values("listing_id"), "amenities": names,
            "listing_amenities": pairs[["listing_id", "amenity_id"]].sort_values(["listing_id", "amenity_id"]),
            "reviews": ny.sort_values("review_id")}


def build_database(tables: dict, path) -> sqlite3.Connection:
    """Create the database from scratch and load the tables in one transaction; foreign keys are enforced."""
    if str(path) != ":memory:":
        Path(path).unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    with con:                                       # commit on success, rollback on error
        for name, t in tables.items():
            marks = ", ".join("?" * t.shape[1])     # placeholders: values never become part of the SQL text
            con.executemany(f"INSERT INTO {name} ({', '.join(t.columns)}) VALUES ({marks})", to_sql_values(t))
    return con


def compare(sql: pd.DataFrame, ref: pd.DataFrame, keys: list, name: str, atol: float = 1e-9, rtol: float = 1e-9) -> dict:
    """Compare a SQL result with its pandas twin, independent of the row order.

    Checked separately: duplicate keys, missing/extra keys, NULL positions, values
    (numbers within atol + rtol * |ref|, everything else exactly). NULLs are never replaced.
    """
    if set(sql.columns) != set(ref.columns):
        raise ValueError(f"{name}: different columns {set(sql.columns) ^ set(ref.columns)}")
    out = {"check": name, "rows_sql": len(sql), "rows_pandas": len(ref),
           "duplicate_keys": int(sql.duplicated(keys).sum() + ref.duplicated(keys).sum())}
    a, b = (t.astype({k: object for k in keys}).set_index(keys) for t in (sql, ref))
    out["missing_keys"], out["extra_keys"] = len(b.index.difference(a.index)), len(a.index.difference(b.index))
    null_diff = value_diff = 0
    max_abs = 0.0
    if out["duplicate_keys"] == 0:
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        for c in b.columns:
            na, nb = a[c].isna().to_numpy(), b[c].isna().to_numpy()
            null_diff += int((na != nb).sum())
            both = ~na & ~nb
            if pd.api.types.is_numeric_dtype(b[c]) or pd.api.types.is_bool_dtype(b[c]):
                x, y = a[c][both].to_numpy(dtype=float), b[c][both].to_numpy(dtype=float)
                d = np.abs(x - y)
                value_diff += int((d > atol + rtol * np.abs(y)).sum())
                max_abs = max(max_abs, float(d.max()) if d.size else 0.0)
            else:
                value_diff += int((a[c][both].astype(str).to_numpy() != b[c][both].astype(str).to_numpy()).sum())
    out.update(null_mismatches=null_diff, value_mismatches=value_diff, max_abs_diff=max_abs)
    out["passed"] = (out["rows_sql"] == out["rows_pandas"]
                     and not any(out[k] for k in ("duplicate_keys", "missing_keys", "extra_keys", "null_mismatches", "value_mismatches")))
    return out
