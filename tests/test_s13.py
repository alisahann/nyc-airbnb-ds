"""Light checks for src/s13_utils.py (synthetic data, in-memory database)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.s13_utils import HOST_COLS, LISTING_COLS, build_database, compare, split_tables

MEDIAN = """SELECT g, AVG(v) AS med FROM (
              SELECT g, v, ROW_NUMBER() OVER (PARTITION BY g ORDER BY v) AS rn, COUNT(*) OVER (PARTITION BY g) AS cnt
              FROM t WHERE v IS NOT NULL)
            WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2) GROUP BY g"""


def _toy():
    df = pd.DataFrame({c: [1.0, 2.0, np.nan] for c in LISTING_COLS})
    df = df.assign(listing_id=[1, 2, 3], host_id=[10, 10, 11], name=["a", None, "c"], latitude=40.0, longitude=-73.0,
                   property_type="x", room_type="y", accommodates=[0, 2, 3], price=[0, 50, 60], minimum_nights=1,
                   maximum_nights=9, instant_bookable=pd.array([True, False, True], dtype="boolean"),
                   neighbourhood=["N1", "N1", "N2"], district=["B", "B", "Q"],
                   amenities=['["Wifi", "Wifi", "TV"]', "[]", '["TV"]'])
    for c in HOST_COLS:
        df[c] = [0.5, 0.5, np.nan]
    df["host_since"] = pd.to_datetime(["2015-02-28", "2015-02-28", None])
    for c in ("host_is_superhost", "host_has_profile_pic", "host_identity_verified"):
        df[c] = pd.array([True, True, None], dtype="boolean")
    reviews = pd.DataFrame({"review_id": [5, 6, 5], "listing_id": [1, 1, 99], "date": ["2020-01-01", "2020-01-02", "2020-01-03"]})
    return df, reviews


def test_build_keeps_nulls_dates_and_zero_price():
    con = build_database(split_tables(*_toy()), ":memory:")
    count = lambda t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    assert [count(t) for t in ("hosts", "neighbourhoods", "listings", "amenities", "listing_amenities", "reviews")] == [2, 2, 3, 2, 3, 2]
    assert con.execute("SELECT host_since, host_is_superhost FROM hosts ORDER BY host_id").fetchall() == [("2015-02-28", 1), (None, None)]
    assert con.execute("SELECT COUNT(*) FROM listings WHERE price = 0").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):     # foreign keys are enforced
        con.execute("INSERT INTO reviews VALUES (7, 12345, '2020-01-01')")


def test_split_rejects_inconsistent_hosts():
    df, reviews = _toy()
    df.loc[1, "host_response_rate"] = 0.9
    with pytest.raises(ValueError):
        split_tables(df, reviews)


def test_window_median_odd_even_null():
    t = pd.DataFrame({"g": list("aaabbbbcd") + ["d"], "v": [3, 1, 2, 4, 1, 3, 2, 7, 5, np.nan]})
    con = sqlite3.connect(":memory:")
    t.to_sql("t", con, index=False)
    ref = t.groupby("g")["v"].median().rename("med").reset_index()
    assert compare(pd.read_sql(MEDIAN, con), ref, ["g"], "median")["passed"]


def test_compare_detects_each_problem():
    ref = pd.DataFrame({"k": [1, 2, 3], "v": [1.0, np.nan, 3.0], "s": ["a", "b", "c"]})
    assert compare(ref.iloc[::-1], ref, ["k"], "order")["passed"]
    assert compare(ref.assign(v=[1.0, 0.0, 3.0]), ref, ["k"], "x")["null_mismatches"] == 1
    assert compare(ref.assign(v=[1.0, np.nan, 3.1]), ref, ["k"], "x")["value_mismatches"] == 1
    assert compare(ref.assign(s=["a", "b", "z"]), ref, ["k"], "x")["value_mismatches"] == 1
    assert compare(ref.assign(k=[1, 2, 4]), ref, ["k"], "x")["missing_keys"] == 1
    assert compare(ref.assign(k=[1, 2, 2]), ref, ["k"], "x")["duplicate_keys"] == 1
    assert not compare(ref.iloc[:2], ref, ["k"], "x")["passed"]
