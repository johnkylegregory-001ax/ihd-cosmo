"""Optional lakehouse connectors (PostgreSQL and DuckDB) with lazy imports."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ihd_cosmo.datasets.loaders import _table_to_gaussian_dataset
from ihd_cosmo.datasets.schema import GaussianDataset, Observable

_SAFE_TABLE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")


def load_from_postgres(
    dsn: str,
    table: str,
    *,
    column_map: Mapping[str, str] | None = None,
    observable: str | Observable | None = None,
    name: str | None = None,
) -> GaussianDataset:
    """Load an observational table from PostgreSQL using optional ``psycopg``."""
    try:
        import psycopg
        from psycopg import sql
    except ImportError as exc:
        raise ImportError(
            "Postgres loading requires optional extra 'psycopg'. "
            "Install with: pip install 'ihd-cosmo[lakehouse]'."
        ) from exc

    if not _SAFE_TABLE_RE.fullmatch(table):
        raise ValueError(
            f"Invalid SQL table identifier {table!r}; expected 'table' or 'schema.table'."
        )

    parts = table.split(".")
    stmt = sql.SQL("SELECT * FROM {}").format(sql.Identifier(*parts))
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(stmt)
            col_names = [desc.name for desc in cur.description]
            rows = cur.fetchall()

    columns: dict[str, list[Any]] = {col: [] for col in col_names}
    for row in rows:
        for col, val in zip(col_names, row):
            columns[col].append(val)

    return _table_to_gaussian_dataset(
        columns,
        source_name=table,
        column_map=column_map,
        observable=observable,
        name=name,
        extra_metadata={"source_backend": "postgres", "table": table},
    )


def load_from_duckdb(
    db_path: str | Path,
    query: str,
    *,
    column_map: Mapping[str, str] | None = None,
    observable: str | Observable | None = None,
    name: str | None = None,
) -> GaussianDataset:
    """Load query results from DuckDB using optional ``duckdb``."""
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "DuckDB loading requires optional extra 'duckdb'. "
            "Install with: pip install 'ihd-cosmo[lakehouse]'."
        ) from exc

    target = str(db_path)
    read_only = target != ":memory:"
    with duckdb.connect(target, read_only=read_only) as conn:
        cur = conn.execute(query)
        col_names = [desc[0] for desc in cur.description]
        rows = cur.fetchall()

    columns: dict[str, list[Any]] = {col: [] for col in col_names}
    for row in rows:
        for col, val in zip(col_names, row):
            columns[col].append(val)

    return _table_to_gaussian_dataset(
        columns,
        source_name=name or "duckdb_query",
        column_map=column_map,
        observable=observable,
        name=name,
        extra_metadata={"source_backend": "duckdb", "db_path": target},
    )
