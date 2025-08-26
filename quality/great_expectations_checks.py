from utils import load_config, build_spark, delta_path
from pyspark.sql import functions as F

def main():
    conf = load_config()
    spark = build_spark("dq_checks", conf)
    df = spark.read.format("delta").load(delta_path(conf, "silver"))

    # Example assertions
    rsrp_range_ok = df.filter((F.col("rsrp") < -140) | (F.col("rsrp") > -44)).count() == 0
    not_null_ok   = df.filter(F.col("timestamp").isNull() | F.col("tower_id").isNull()).count() == 0

    if not (rsrp_range_ok and not_null_ok):
        raise RuntimeError("Data Quality failed for Silver tier.")
    print("DQ checks passed ")

if __name__ == "__main__":
    main()
