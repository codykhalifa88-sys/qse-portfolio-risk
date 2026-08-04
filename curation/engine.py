"""The only DuckDB connection factory. Small dataset here (~30k rows), so the
settings are about determinism rather than memory: TimeZone pinned to UTC so
DATE rendering does not depend on the host locale, which is a reproducibility
bug that only shows up when CI disagrees with a laptop."""

import duckdb


def connect(memory_limit: str = "512MB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(config={"memory_limit": memory_limit, "threads": threads})
    con.execute("SET TimeZone='UTC';")
    return con
