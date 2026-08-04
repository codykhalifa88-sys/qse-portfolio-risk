"""Downloads daily prices for the QSE universe, cached to disk.

Yahoo's chart endpoint is the only reachable source carrying Qatar Exchange
tickers -- the QSE site itself times out from this environment, tested rather
than assumed. Raw closes are used and returns computed here; corporate actions
are NOT adjusted, which is stated as a limitation rather than papered over.
"""

import datetime as dt
import json
import logging
import pathlib
import time
import urllib.request

from ingestion.universe import UNIVERSE

RAW = pathlib.Path(__file__).parent.parent / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
START = dt.datetime(2019, 1, 1)

log = logging.getLogger(__name__)


def fetch_one(ticker: str, force: bool = False) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / f"{ticker.replace('.', '_')}.json"
    if dest.exists() and not force:
        return json.loads(dest.read_text())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?period1={int(START.timestamp())}&period2={int(time.time())}&interval=1d")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=45) as r:
        payload = json.load(r)
    dest.write_text(json.dumps(payload))
    log.info("fetched %s", ticker)
    return payload


def to_rows(ticker: str, payload: dict) -> list[dict]:
    """Null closes are DROPPED, never forward-filled.

    A forward fill yields a zero return, and zeros bias every covariance in
    this project toward zero -- which would make the market look more
    diversifiable than it is. That is the exact error the analysis exists to
    measure, so fabricating it in the data would be self-defeating.
    """
    res = payload["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    out = []
    for i, t in enumerate(res["timestamp"]):
        c = q["close"][i]
        if c is None or c <= 0:
            continue
        out.append({"ticker": ticker, "date": dt.date.fromtimestamp(t).isoformat(),
                    "close": c, "volume": q["volume"][i]})
    return out


def run(force: bool = False) -> dict[str, int]:
    counts = {}
    for tk in UNIVERSE:
        counts[tk] = len(to_rows(tk, fetch_one(tk, force)))
        time.sleep(0.4)
    return counts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s fetch %(message)s")
    for k, v in run().items():
        print(f"{k:10} {v:>5} bars")
