import logging
import time
from typing import Any

import pandas as pd
from cassandra.cluster import (
    EXEC_PROFILE_DEFAULT,
    Cluster,
    ExecutionProfile,
    NoHostAvailable,
)
from cassandra.concurrent import execute_concurrent_with_args
from cassandra.policies import RoundRobinPolicy

from dataset import aggregate_olap, measure_ms
from helpers.config import BenchConfig

log = logging.getLogger("bench")
CONNECT_RETRIES = 15
RETRY_DELAY_SEC = 5


def connect_cassandra(cfg: BenchConfig) -> tuple[Cluster, Any]:
    profile = ExecutionProfile(load_balancing_policy=RoundRobinPolicy())

    for attempt in range(1, CONNECT_RETRIES + 1):
        # protocol_version=5 matches cassandra 4.1 without downgrade warnings
        cluster = Cluster(
            contact_points=cfg.cassandra_hosts,
            port=cfg.cassandra_port,
            protocol_version=5,
            execution_profiles={EXEC_PROFILE_DEFAULT: profile},
        )
        try:
            return cluster, cluster.connect()
        except NoHostAvailable as err:
            cluster.shutdown()
            if attempt == CONNECT_RETRIES:
                raise ConnectionError(
                    f"cannot connect to cassandra at {cfg.cassandra_hosts}:{cfg.cassandra_port}"
                ) from err
            log.info("waiting for cassandra port %d (%d/%d)...", cfg.cassandra_port, attempt, CONNECT_RETRIES)
            time.sleep(RETRY_DELAY_SEC)

    raise RuntimeError("unreachable cassandra connection state")


def bench_cassandra(
    df: pd.DataFrame,
    cfg: BenchConfig,
    target_climate: str,
    target_month: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ks = cfg.cassandra_keyspace
    fq_tbl = f"{ks}.{cfg.cassandra_table}"

    cluster, session = connect_cassandra(cfg)
    try:
        session.execute(
            f"CREATE KEYSPACE IF NOT EXISTS {ks} "
            f"WITH replication = {{'class': 'SimpleStrategy', 'replication_factor': '{cfg.cassandra_rf}'}};"
        )
        session.execute(f"DROP TABLE IF EXISTS {fq_tbl};")
        session.execute(f"""
            CREATE TABLE {fq_tbl} (
                scene_id text, spatial_id int, split text, climate text, landcover text,
                s1_timestamp_ms bigint, s2_timestamp_ms bigint, s1_s2_gap_hours double,
                utm_epsg text, month int, center_lat double, center_lon double,
                PRIMARY KEY ((climate), month, scene_id)
            );
        """)

        n_rows = cfg.cassandra_rows
        prepared = session.prepare(f"""
            INSERT INTO {fq_tbl} (
                scene_id, spatial_id, split, climate, landcover, s1_timestamp_ms,
                s2_timestamp_ms, s1_s2_gap_hours, utm_epsg, month, center_lat, center_lon
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """)
        rows = list(df.head(n_rows).itertuples(index=False))
        execute_concurrent_with_args(session, prepared, rows, concurrency=cfg.cassandra_concurrency)

        lookup_q = (
            f"SELECT scene_id, landcover, center_lat, center_lon FROM {fq_tbl} "
            f"WHERE climate = %s AND month = %s LIMIT {cfg.lookup_limit};"
        )
        lookup_ms, lookup_res = measure_ms(
            lambda: list(session.execute(lookup_q, (target_climate, target_month))),
            runs=5, warmup=2, label="cassandra:lookup",
        )

        target_scene = df["scene_id"].iloc[0]
        update_q = (
            f"UPDATE {fq_tbl} SET split = %s "
            f"WHERE climate = %s AND month = %s AND scene_id = %s;"
        )
        update_ms, _ = measure_ms(
            lambda: session.execute(
                update_q,
                (cfg.cassandra_verified_split, target_climate, target_month, target_scene),
            ),
            runs=5, warmup=1, label="cassandra:update",
        )

        cols_sql = ", ".join(cfg.olap_cols)

        def run_olap() -> pd.DataFrame:
            scan_df = pd.DataFrame(list(session.execute(f"SELECT {cols_sql} FROM {fq_tbl};")))
            return aggregate_olap(scan_df, cfg.groupby_cols, cfg.metric_col)

        olap_ms, olap_res = measure_ms(run_olap, runs=3, warmup=1, label="cassandra:olap")

        bench = {
            "Storage Layer": "Apache Cassandra (Operational AP)",
            "Point-Lookup (ms)": round(lookup_ms, 2),
            "OLAP Scan Raw (ms)": round(olap_ms, 2),
            "OLAP Multi-Batch Scan (ms)": f"{olap_ms:.2f} ({n_rows // 1000}k rows)",
            "Metadata Update Latency (ms)": round(update_ms, 2),
            "Storage Size (MB)": "N/A (SSTable)",
        }
        samples = {
            "lookup_sample": pd.DataFrame([r._asdict() for r in lookup_res[:3]]) if lookup_res else None,
            "olap_sample": olap_res.head(5) if olap_res is not None else None,
        }
        return bench, samples
    finally:
        cluster.shutdown()