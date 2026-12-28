"""Observatory dataset abstractions, fail-closed guards, loaders, and fixtures."""

from ihd_cosmo.datasets.lakehouse import load_from_duckdb, load_from_postgres
from ihd_cosmo.datasets.loaders import (
    DATA_DIR,
    compute_file_sha256,
    list_builtins,
    load_builtin,
    load_csv,
    load_desi_bao,
    load_fits,
    load_parquet,
    load_tabulated_grid,
)
from ihd_cosmo.datasets.schema import (
    BLOCKED_DATASETS,
    BlockedDatasetError,
    CovarianceError,
    GaussianDataset,
    JointDataset,
    Observable,
    TabulatedGridDataset,
    check_blocked_dataset,
    parse_observable,
)

__all__ = [
    "BLOCKED_DATASETS",
    "BlockedDatasetError",
    "CovarianceError",
    "DATA_DIR",
    "GaussianDataset",
    "JointDataset",
    "Observable",
    "TabulatedGridDataset",
    "check_blocked_dataset",
    "compute_file_sha256",
    "list_builtins",
    "load_builtin",
    "load_csv",
    "load_desi_bao",
    "load_fits",
    "load_from_duckdb",
    "load_from_postgres",
    "load_parquet",
    "load_tabulated_grid",
    "parse_observable",
]
