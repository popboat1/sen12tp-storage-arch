# SEN12TP Storage Architecture Benchmark

Benchmark penyimpanan katalog metadata **SEN12TP** yang membandingkan **Apache Cassandra 4.1**, **MinIO + Delta Lake (Z-Ordered)**, dan **Raw Multi-Batch Parquet** (40 file batch).

## Prasyarat

- Docker Desktop (dengan `docker compose`)
- Python 3.13
- File `sen12tp-metadata.json` di folder root proyek

Install dependensi Python:

```bash
pip install numpy pandas pyarrow s3fs cassandra-driver deltalake matplotlib
```

## Cara Menjalankan

1. **Nyalakan container Cassandra & MinIO:**

   ```bash
   docker compose up -d
   ```

   - Cassandra: `127.0.0.1:9043`
   - MinIO API: `127.0.0.1:9000`
   - MinIO Console: `127.0.0.1:9001` (login: `admin` / `password123`)

   Cassandra biasanya butuh sekitar 30–60 detik untuk siap, namun script sudah dilengkapi *auto-retry*.

2. **Aktifkan virtual environment:**

   - **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS / WSL2:**
     ```bash
     source .venv/bin/activate
     ```

3. **Jalankan benchmark:**

   ```bash
   python main.py
   ```

   Parameter utama (`scale_factor=100`, `cassandra_rows=25_000`, `num_batches=40`) bisa diubah langsung di `main.py`. Output tersimpan di:
   - `results/benchmark_results_v2.csv`
   - `results/benchmark_chart.png`

4. **Hentikan container setelah selesai:**

   ```bash
   docker compose down
   ```

### result

![comparison](results/benchmark_chart.png)

| Storage Layer | Point-Lookup (ms) | OLAP Multi-Batch Scan (ms) | Metadata Update Latency (ms) | Storage Size (MB) |
| :--- | :---: | :---: | :---: | :---: |
| Apache Cassandra (Operational AP) | 9.72 | 168.09 (25k rows) | 7.52 | N/A (SSTable) |
| MinIO + Delta Lake (Z-Ordered) | 27.93 | 37.07 (231.9k rows) | 127.17 | 13.05 |
| Baseline: Raw Multi-Batch Parquet | 210.54 | 203.25 (231.9k rows) | 2371.08 | 9.46 |