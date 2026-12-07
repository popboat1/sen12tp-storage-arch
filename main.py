import logging
import sys
import warnings

import pandas as pd

from dataset import load_and_scale_dataset
from helpers.cassandra_bench import bench_cassandra
from helpers.config import BenchConfig
from helpers.lakehouse_bench import bench_delta_lake, bench_raw_parquet, init_s3
from helpers.report import plot_benchmark_results, save_and_print_report

warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("bench")


def main() -> None:
    cfg = BenchConfig(
        scale_factor=100,
        cassandra_rows=25_000,
        num_batches=40,
    )
    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = load_and_scale_dataset(cfg)
        target_climate = str(df["climate"].iloc[0])
        target_month = int(df["month"].iloc[0])

        s3, storage_options = init_s3(cfg)

        # run sequentially to prevent s3/disk i/o contention from skewing latencies
        cass_res, _ = bench_cassandra(df, cfg, target_climate, target_month)
        delta_res, delta_samples = bench_delta_lake(df, s3, storage_options, cfg, target_climate, target_month)
        pq_res, _ = bench_raw_parquet(df, s3, cfg, target_climate, target_month)

        res_df = pd.DataFrame([cass_res, delta_res, pq_res])
        plot_benchmark_results(res_df, cfg.chart_path)
        save_and_print_report(
            res_df,
            delta_samples,
            target_climate,
            target_month,
            len(df),
            cfg.csv_path,
        )
    except Exception as err:
        log.error("benchmark aborted: %s", err)
        sys.exit(1)


if __name__ == "__main__":
    main()