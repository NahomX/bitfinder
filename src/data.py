"""Load and cross-check BTC daily OHLCV.

Primary: Yahoo Finance chart endpoint (BTC-USD, UTC-midnight closes).
Secondary: CryptoCompare histoday (BTC/USD aggregated, paginated).
"""
from __future__ import annotations
import hashlib
import time
from pathlib import Path
from io import StringIO
import requests
import pandas as pd

ART = Path(__file__).resolve().parent.parent / "artifacts"
ART.mkdir(exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (bitfinder/1.0)"}


def _yahoo_chart(start_date: str, end_date: str) -> pd.DataFrame:
    s = int(pd.Timestamp(start_date).timestamp())
    e = int(pd.Timestamp(end_date).timestamp()) + 86400
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/BTC-USD"
        f"?period1={s}&period2={e}&interval=1d"
    )
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    j = r.json()
    res = j["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": pd.to_datetime(ts, unit="s", utc=True).tz_convert(None).normalize(),
        "open": q["open"],
        "high": q["high"],
        "low": q["low"],
        "close": q["close"],
        "volume": q["volume"],
    })
    df = df.dropna(subset=["close"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df


def _cryptocompare_paginated(start_date: str, end_date: str) -> pd.DataFrame:
    """Walk back from end_date in 2000-day chunks until we cover start_date."""
    start_ts = int(pd.Timestamp(start_date).timestamp())
    end_ts = int(pd.Timestamp(end_date).timestamp())
    rows = []
    to_ts = end_ts
    while True:
        r = requests.get(
            "https://min-api.cryptocompare.com/data/v2/histoday",
            params={"fsym": "BTC", "tsym": "USD", "limit": 2000, "toTs": to_ts},
            headers=HEADERS, timeout=30,
        )
        r.raise_for_status()
        j = r.json()
        if j.get("Response") != "Success":
            break
        data = j["Data"]["Data"]
        if not data:
            break
        rows.extend(data)
        earliest = data[0]["time"]
        if earliest <= start_ts:
            break
        to_ts = earliest - 86400
        time.sleep(0.2)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(None).dt.normalize()
    df = df[["date", "open", "high", "low", "close", "volumeto"]].rename(columns={"volumeto": "volume"})
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))].reset_index(drop=True)
    df = df[df["close"] > 0].reset_index(drop=True)
    return df


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def cross_check(primary: pd.DataFrame, secondary: pd.DataFrame) -> dict:
    m = pd.merge(primary, secondary, on="date", suffixes=("_p", "_s"))
    if not len(m):
        return {"error": "no overlap"}
    m["rel_diff"] = (m["close_p"] - m["close_s"]) / m["close_s"]
    abs_rel = m["rel_diff"].abs()
    worst = m.nlargest(5, "rel_diff", keep="all").sort_values("rel_diff", key=abs, ascending=False)[
        ["date", "close_p", "close_s", "rel_diff"]
    ].head(5)
    return {
        "n_days_overlap": int(len(m)),
        "n_days_diff_gt_0_5pct": int((abs_rel > 0.005).sum()),
        "pct_days_diff_gt_0_5pct": float((abs_rel > 0.005).mean()),
        "max_abs_rel_diff": float(abs_rel.max()),
        "median_abs_rel_diff": float(abs_rel.median()),
        "first_day_overlap": str(m["date"].min().date()),
        "last_day_overlap": str(m["date"].max().date()),
        "worst_5_disagreements": worst.to_dict(orient="records"),
    }


def load_btc(start_date: str = "2017-01-01", end_date: str = "2026-04-19"):
    primary = _yahoo_chart(start_date, end_date)
    try:
        secondary = _cryptocompare_paginated(start_date, end_date)
        xc_source = "cryptocompare_histoday"
    except Exception as e:
        secondary = pd.DataFrame()
        xc_source = f"failed: {type(e).__name__}: {e}"
    xc = cross_check(primary, secondary) if len(secondary) else {"error": "no secondary", "secondary_error": xc_source}
    xc["primary_source"] = "yahoo_chart_v8_BTC-USD"
    xc["secondary_source"] = xc_source
    xc["primary_first"] = str(primary["date"].min().date())
    xc["primary_last"] = str(primary["date"].max().date())
    xc["primary_rows"] = int(len(primary))
    return primary, xc, secondary


if __name__ == "__main__":
    import json, sys
    start = "2017-01-01"
    end = sys.argv[1] if len(sys.argv) > 1 else "2026-04-19"
    print(f"fetching yahoo + cryptocompare {start} to {end}...")
    p, xc, s = load_btc(start, end)
    p_path = ART / "btc_ohlcv.csv"
    s_path = ART / "btc_ohlcv_xcheck.csv"
    p.to_csv(p_path, index=False)
    if len(s):
        s.to_csv(s_path, index=False)
    xc["primary_sha256"] = sha256_of(p_path)
    if len(s):
        xc["secondary_sha256"] = sha256_of(s_path)
    (ART / "data_source_report.json").write_text(json.dumps(xc, indent=2, default=str))
    summary = {k: v for k, v in xc.items() if k != "worst_5_disagreements"}
    print(json.dumps(summary, indent=2, default=str))
