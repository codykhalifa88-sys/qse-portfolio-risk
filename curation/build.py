"""Aligns the universe onto common trading days and computes log returns.

INNER JOIN on dates, never forward-fill. Every asset must have traded for a
date to enter the panel. Filling gaps would inject zero returns, and zeros bias
correlations toward zero -- which is precisely the quantity this project
measures, so fabricating it would invalidate the whole analysis.

The cost is stated: assets that listed late (Baladna, 2019 IPO) shorten the
common window for everyone. The alternative -- dropping them -- would bias the
universe toward survivors. The window length is reported rather than hidden.
"""

import json
import logging
import pathlib

import numpy as np

from curation.engine import connect
from ingestion.fetch import to_rows
from ingestion.universe import UNIVERSE

ROOT = pathlib.Path(__file__).parent.parent
CURATED = ROOT / "data" / "curated"
log = logging.getLogger(__name__)


def build() -> dict:
    CURATED.mkdir(parents=True, exist_ok=True)
    con = connect()
    rows = []
    for tk in UNIVERSE:
        p = ROOT / "data" / "raw" / f"{tk.replace('.', '_')}.json"
        rows.extend(to_rows(tk, json.loads(p.read_text())))

    con.execute("CREATE TABLE px(ticker VARCHAR, date DATE, close DOUBLE, volume BIGINT)")
    con.executemany("INSERT INTO px VALUES (?,?,?,?)",
                    [(r["ticker"], r["date"], r["close"], r["volume"]) for r in rows])
    con.execute("""
        CREATE TABLE returns AS
        SELECT ticker, date,
               ln(close / lag(close) OVER (PARTITION BY ticker ORDER BY date)) AS ret
        FROM px QUALIFY ret IS NOT NULL
    """)
    n = len(UNIVERSE)
    con.execute(f"""
        CREATE TABLE common AS
        SELECT date FROM returns GROUP BY date HAVING count(*) = {n}
    """)
    total = con.execute("SELECT count(DISTINCT date) FROM returns").fetchone()[0]
    kept = con.execute("SELECT count(*) FROM common").fetchone()[0]
    log.info("common trading days: %d of %d (%.1f%%)", kept, total, 100 * kept / total)

    for t in ("px", "returns", "common"):
        con.execute(f"COPY {t} TO '{CURATED}/{t}.parquet' (FORMAT parquet, COMPRESSION zstd)")
    con.close()
    return {"rows": len(rows), "common_days": kept, "all_days": total}


def load_matrix() -> tuple[np.ndarray, list[str], list[str]]:
    """(T x N returns, tickers, dates) on common days only."""
    con = connect()
    tickers = sorted(UNIVERSE)
    cols = ", ".join(
        f"max(ret) FILTER (WHERE ticker='{t}') AS \"{t}\"" for t in tickers
    )
    d = con.execute(f"""
        SELECT date, {cols}
        FROM read_parquet('{CURATED}/returns.parquet')
        WHERE date IN (SELECT date FROM read_parquet('{CURATED}/common.parquet'))
        GROUP BY date ORDER BY date
    """).fetchnumpy()
    con.close()
    dates = [str(x)[:10] for x in d["date"]]
    M = np.column_stack([d[t].astype(np.float64) for t in tickers])
    return M, tickers, dates


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s curate %(message)s")
    print(build())
