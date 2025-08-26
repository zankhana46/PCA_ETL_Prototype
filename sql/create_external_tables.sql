-- Hive/Trino/Presto external tables over Delta/Parquet paths (adjust for your engine)

CREATE EXTERNAL TABLE IF NOT EXISTS telco_bronze (
  timestamp timestamp,
  region string,
  tower_id string,
  device_id string,
  rsrp double,
  rsrq double,
  freq_mhz double,
  pci int,
  lat double,
  lon double,
  vendor string,
  bandwidth_mhz double
)
PARTITIONED BY (ingest_date date, region string)
STORED AS DELTA
LOCATION 's3://jio-data/delta/bronze/tower_logs';

CREATE EXTERNAL TABLE IF NOT EXISTS telco_gold_pca (
  timestamp timestamp,
  region string,
  tower_id string,
  device_id string,
  pca_features array<double>
)
PARTITIONED BY (ingest_date date, region string)
STORED AS DELTA
LOCATION 's3://jio-data/delta/gold/pca_features';
