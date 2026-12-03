"""Pull news headline timestamps per stock, for counting news per day (M5).

Needs Workspace open and signed in, and LSEG_APP_KEY in .env (see fetch_lseg.py).

Usage (from the repo root):
    uv run python src/fetch_news.py                 # validation years, all names
    uv run python src/fetch_news.py --limit 150     # first 150 names only
    uv run python src/fetch_news.py --rics AAPL.OQ --start 2020-06-01 --end 2020-07-01

Output: data/m5/news/<ric>.parquet with one row per headline: its timestamp
(UTC), story id and source code. No headline text is stored. Gitignored.

Cost. LSEG returns at most 100 headlines per request, so each stock is paged
backwards through time. A typical stock needs about 100 requests for three
years; the largest need over a thousand. Names are pulled in a fixed random
order, so stopping early (or --limit) leaves an unbiased sample of names, and
running again continues where it stopped.

Scope. Only the validation years are pulled, so news cannot be a training
input: it supports analysis inside 2019-21 only.

Leakage rule for M5: timestamps are UTC. The US close is 16:00 New York time
(20:00 or 21:00 UTC). A headline after the close belongs to the next trading day.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_lseg import ROOT, open_session

NEWS_DIR = ROOT / "data" / "m5" / "news"
PAGE = 100  # LSEG's cap per request


def news_code(ric: str) -> str:
    """News is tagged with the primary RIC: no delisting suffix, .O for Nasdaq."""
    base = ric.split("^")[0]
    return base[:-1] if base.endswith(".OQ") else base


def validation_names(seed: int = 0) -> list[str]:
    """Names with validation tokens, in a fixed random order."""
    tok = pd.read_parquet(ROOT / "data" / "tokens" / "sp500_v256.parquet", columns=["ric", "split"])
    names = sorted(tok.loc[tok["split"] == "val", "ric"].unique())
    return list(np.random.default_rng(seed).permutation(names))


def get_page(ld, query, start, end, tries=4):
    for attempt in range(tries):
        try:
            return ld.news.get_headlines(query=query, start=start, end=end, count=PAGE)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(15 * (attempt + 1))


def fetch_headlines(ld, ric, start, end, max_requests=5000):
    """Page backwards from `end` to `start`. Returns (frame, requests made)."""
    query = f"R:{news_code(ric)} AND Language:LEN"
    frames, requests, cur_end = [], 0, pd.Timestamp(end)
    while requests < max_requests:
        h = get_page(ld, query, start, cur_end.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3])
        requests += 1
        if h is None or len(h) == 0:
            break
        ts = pd.to_datetime(h.index).tz_localize(None)
        frames.append(pd.DataFrame({
            "timestamp": ts,
            "story_id": h["storyId"].astype(str).to_numpy(),
            "source": h["sourceCode"].astype(str).to_numpy(),
        }))
        if len(h) < PAGE:
            break
        earlier = ts.min() - pd.Timedelta(milliseconds=1)
        if earlier >= cur_end:  # no progress: stop rather than loop forever
            break
        cur_end = earlier
    if not frames:
        return pd.DataFrame(columns=["timestamp", "story_id", "source"]), requests
    df = pd.concat(frames).drop_duplicates("story_id").sort_values("timestamp").reset_index(drop=True)
    return df, requests


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rics", nargs="+", default=None, help="default: names with validation tokens")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2022-01-01")
    p.add_argument("--limit", type=int, default=None, help="stop after this many names")
    p.add_argument("--refetch", action="store_true")
    a = p.parse_args()

    names = a.rics or validation_names()
    if a.limit:
        names = names[:a.limit]
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    summary = NEWS_DIR / "_summary.csv"

    ld = open_session()
    done = skipped = bad_run = total_req = 0
    failed, t0 = [], time.time()
    try:
        for i, ric in enumerate(names, 1):
            path = NEWS_DIR / f"{ric}.parquet"
            if path.exists() and not a.refetch:
                skipped += 1
                continue
            try:
                df, requests = fetch_headlines(ld, ric, a.start, a.end)
            except Exception as e:
                failed.append((ric, f"{type(e).__name__}: {str(e)[:160]}"))
                bad_run += 1
                if bad_run >= 5:
                    print(f"[news] 5 names failed in a row; stopping. Last error: {failed[-1][1]}", flush=True)
                    break
                continue
            bad_run = 0
            df.to_parquet(path, index=False)
            total_req += requests
            done += 1
            row = {"ric": ric, "headlines": len(df), "requests": requests,
                   "days_with_news": int(df["timestamp"].dt.normalize().nunique()),
                   "first": df["timestamp"].min(), "last": df["timestamp"].max()}
            pd.DataFrame([row]).to_csv(summary, index=False, mode="a", header=not summary.exists())
            if done % 10 == 0:
                print(f"[news] {i}/{len(names)} names, {total_req} requests, "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
    finally:
        ld.close_session()
        (NEWS_DIR / "_failed.json").write_text(json.dumps(failed, indent=1))
        print(f"[news] saved {done}, {skipped} already present, {len(failed)} failed, "
              f"of {len(names)}; {total_req} requests", flush=True)


if __name__ == "__main__":
    main()
