"""Load hourly BTC/USD from CryptoCompare, aggregate to 4-hour bars, cross-check.

Aggregation rule for 4h bars (UTC-aligned at 00,04,08,12,16,20):
  open  = first hourly open in the 4-bar block
  high  = max of hourly highs in the block
  low   = min of hourly lows in the block
  close = last hourly close in the block
  volume = sum of hourly volumes
A 4h bar is emitted only if all 4 hourly bars in its block are present.
"""
from __future__ import annotations
import hashlib, time
from pathlib import Path
import requests
import pandas as pd
import numpy as np

ART = Path(__file__).resolve().parent.parent / "artifacts"
ART.mkdir(exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (bitfinder/2.0)"}


def fetch_cc_hourly(start_date: str, end_date: str) -> pd.DataFrame:
    """Paginate histohour by walking back from end_date in 2000-hour chunks."""
    start_ts = int(pd.Timestamp(start_date).timestamp())
    end_ts = int(pd.Timestamp(end_date).timestamp())
    rows = []
    to_ts = end_ts
    n_requests = 0
    while True:
        r = requests.get(
            "https://min-api.cryptocompare.com/data/v2/histohour",
            params={"fsym": "BTC", "tsym": "USD", "limit": 2000, "toTs": to_ts},
            headers=HEADERS, timeout=60,
        )
        r.raise_for_status()
        j = r.json()
        if j.get("Response") != "Success":
            print(f"  CC error: {j.get('Message')}")
            break
        data = j["Data"]["Data"]
        if not data:
            break
        rows.extend(data)
        n_requests += 1
        earliest = data[0]["time"]
        if earliest <= start_ts:
            break
        to_ts = earliest - 3600
        if n_requests % 5 == 0:
            print(f"  fetched {n_requests} chunks, earliest={pd.Timestamp(earliest, unit='s')}")
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(None)
    df = df[["timestamp", "open", "high", "low", "close", "volumeto"]].rename(columns={"volumeto": "volume"})
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df = df[(df["timestamp"] >= pd.Timestamp(start_date)) & (df["timestamp"] <= pd.Timestamp(end_date))]
    df = df[df["close"] > 0].reset_index(drop=True)
    return df


def fetch_bitstamp_hourly(start_date: str, end_date: str) -> pd.DataFrame:
    """Bitstamp public OHLC, max 1000 bars per request, step=3600 (1h)."""
    start_ts = int(pd.Timestamp(start_date).timestamp())
    end_ts = int(pd.Timestamp(end_date).timestamp())
    rows = []
    cur = start_ts
    while cur < end_ts:
        r = requests.get(
            "https://www.bitstamp.net/api/v2/ohlc/btcusd/",
            params={"step": 3600, "limit": 1000, "start": cur, "end": min(end_ts, cur + 1000 * 3600)},
            headers=HEADERS, timeout=60,
        )
        if r.status_code != 200:
            print(f"  bitstamp status {r.status_code}; abort secondary")
            return pd.DataFrame()
        j = r.json()
        d = j.get("data", {}).get("ohlc", [])
        if not d:
            break
        rows.extend(d)
        last_ts = int(d[-1]["timestamp"])
        if last_ts <= cur:
            break
        cur = last_ts + 3600
        time.sleep(0.2)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True).dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return df


def aggregate_to_4h(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate UTC-aligned 4-hour bars from hourly OHLCV."""
    df = df_hourly.copy()
    df["bucket"] = df["timestamp"].dt.floor("4h")
    g = df.groupby("bucket")
    agg = pd.DataFrame({
        "timestamp": g["bucket"].first(),
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "n_hourly": g.size(),
    }).reset_index(drop=True)
    # require all 4 hourly bars present
    agg = agg[agg["n_hourly"] == 4].drop(columns=["n_hourly"]).reset_index(drop=True)
    return agg


def cross_check_4h(primary: pd.DataFrame, secondary: pd.DataFrame) -> dict:
    m = pd.merge(primary, secondary, on="timestamp", suffixes=("_p", "_s"))
    if not len(m):
        return {"error": "no overlap"}
    m["rel_diff"] = (m["close_p"] - m["close_s"]) / m["close_s"]
    abs_rel = m["rel_diff"].abs()
    m["abs_rel"] = abs_rel
    by_year = m.assign(year=m["timestamp"].dt.year).groupby("year").agg(
        n=("rel_diff", "size"),
        pct_gt_0_5=("abs_rel", lambda x: float((x > 0.005).mean())),
        median=("abs_rel", "median"),
    ).to_dict(orient="index")
    return {
        "n_bars_overlap": int(len(m)),
        "n_bars_diff_gt_0_5pct": int((abs_rel > 0.005).sum()),
        "pct_bars_diff_gt_0_5pct": float((abs_rel > 0.005).mean()),
        "max_abs_rel_diff": float(abs_rel.max()),
        "median_abs_rel_diff": float(abs_rel.median()),
        "first_overlap": str(m["timestamp"].min()),
        "last_overlap": str(m["timestamp"].max()),
        "by_year": {int(k): v for k, v in by_year.items()},
    }


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    import json
    start = "2017-01-01"
    end = "2026-04-30"
    print(f"fetching CryptoCompare hourly {start}..{end} (paginated)...")
    primary_h = fetch_cc_hourly(start, end)
    print(f"  hourly rows: {len(primary_h)}")
    print("aggregating to 4h...")
    primary_4h = aggregate_to_4h(primary_h)
    print(f"  4h rows: {len(primary_4h)} (expected ~{(pd.Timestamp(end) - pd.Timestamp(start)).days * 6})")
    primary_4h.to_csv(ART / "btc_4h.csv", index=False)
    primary_h.to_csv(ART / "btc_hourly.csv", index=False)
    # Bitstamp cross-check is slow; do a sub-period (last 2 years) at least
    xc_start = (pd.Timestamp(end) - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
    print(f"fetching Bitstamp hourly cross-check {xc_start}..{end}...")
    sec_h = fetch_bitstamp_hourly(xc_start, end)
    if len(sec_h):
        sec_4h = aggregate_to_4h(sec_h)
        sec_4h.to_csv(ART / "btc_4h_xcheck.csv", index=False)
        xc = cross_check_4h(primary_4h, sec_4h)
    else:
        xc = {"error": "bitstamp secondary failed", "n_bars_overlap": 0}
    xc["primary_source"] = "cryptocompare_histohour_aggregated_to_4h"
    xc["secondary_source"] = "bitstamp_v2_ohlc_aggregated_to_4h"
    xc["primary_rows"] = int(len(primary_4h))
    xc["primary_first"] = str(primary_4h["timestamp"].min())
    xc["primary_last"] = str(primary_4h["timestamp"].max())
    xc["primary_sha256"] = sha256_of(ART / "btc_4h.csv")
    (ART / "data_source_report.json").write_text(json.dumps(xc, indent=2, default=str))
    print(json.dumps({k: v for k, v in xc.items() if k != "by_year"}, indent=2, default=str))
