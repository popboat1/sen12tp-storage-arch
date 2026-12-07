import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BenchConfig:
    # paths
    input_geojson: Path = Path("sen12tp-metadata.json")
    results_dir: Path = Path("results")
    output_csv: str = "benchmark_results_v2.csv"
    output_chart: str = "benchmark_chart.png"

    # simulation
    seed: int = 42
    scale_factor: int = 100
    coord_jitter_std: float = 0.05
    gap_hours_range: tuple[float, float] = (0.1, 24.0)

    # workload
    lookup_split: str = "train"
    lookup_limit: int = 10
    update_target_split: str = "test"
    update_target_month: int = 12
    update_new_split: str = "test_verified"
    cassandra_verified_split: str = "verified"
    olap_cols: list[str] = field(default_factory=lambda: ["climate", "landcover", "s1_s2_gap_hours"])
    groupby_cols: list[str] = field(default_factory=lambda: ["climate", "landcover"])
    metric_col: str = "s1_s2_gap_hours"

    # cassandra
    cassandra_hosts: list[str] = field(default_factory=lambda: ["127.0.0.1"])
    cassandra_port: int = 9043
    cassandra_keyspace: str = "sen12tp_ks"
    cassandra_table: str = "scene_catalog"
    cassandra_rf: int = 1
    cassandra_rows: int = 25_000
    cassandra_concurrency: int = 150

    # minio / s3
    s3_endpoint: str = field(default_factory=lambda: os.getenv("S3_ENDPOINT_URL", "http://127.0.0.1:9000"))
    s3_access_key: str = field(default_factory=lambda: os.getenv("S3_ACCESS_KEY", "admin"))
    s3_secret_key: str = field(default_factory=lambda: os.getenv("S3_SECRET_KEY", "password123"))
    s3_region: str = "us-east-1"
    s3_bucket: str = "sen12tp-lakehouse"
    delta_prefix: str = "delta_catalog_optimized"
    raw_parquet_prefix: str = "baseline_raw_parquet_batches"
    num_batches: int = 40
    compression: str = "snappy"
    partition_cols: list[str] = field(default_factory=lambda: ["split"])
    z_order_cols: list[str] = field(default_factory=lambda: ["climate", "month"])

    @property
    def csv_path(self) -> Path:
        return self.results_dir / self.output_csv

    @property
    def chart_path(self) -> Path:
        return self.results_dir / self.output_chart