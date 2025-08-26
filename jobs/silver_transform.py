# Silver: Clean + Validate + Feature Engineering
# We engineered time-of-day cyclic features and rolling stats (great for PCA).
# We avoided heavy UDFs; pure Spark SQL functions scale better.

from pyspark.sql import functions as F, Window
from pyspark.sql import types as T
from utils import load_config, build_spark, delta_path

def winsorize(col, lower=0.01, upper=0.99):
    return F.when(col < F.expr(f"percentile_approx({col._jc.toString()}, {lower})"), 
                  F.expr(f"percentile_approx({col._jc.toString()}, {lower})")) \
            .when(col > F.expr(f"percentile_approx({col._jc.toString()}, {upper})"), 
                  F.expr(f"percentile_approx({col._jc.toString()}, {upper})")) \
            .otherwise(col)

def main():
    conf = load_config()
    spark = build_spark("silver_transform", conf)

    bronze = spark.read.format("delta").load(delta_path(conf, "bronze"))

    # Basic validation / cleaning
    sconf = conf["schema"]
    df = (bronze
        .dropDuplicates(["timestamp","tower_id","device_id"])  # dedupe
        .filter((F.col("rsrp").isNotNull()) & (F.col("rsrq").isNotNull()))
        .filter((F.col("rsrp") >= sconf["rsrp_min"]) & (F.col("rsrp") <= sconf["rsrp_max"]))
        .withColumn("hour", F.hour("timestamp"))
        .withColumn("dow", F.dayofweek("timestamp"))
        .withColumn("sin_hour", F.sin(2*3.14159*(F.col("hour")/24.0)))
        .withColumn("cos_hour", F.cos(2*3.14159*(F.col("hour")/24.0)))
    )

    # Rolling stats per tower (last 1 hour window over ordered timestamps)
    w = (Window
         .partitionBy("tower_id")
         .orderBy(F.col("timestamp").cast("long"))
         .rangeBetween(-3600, 0))   # last 3600 seconds

    df = (df
        .withColumn("rsrp_roll_mean_1h", F.avg("rsrp").over(w))
        .withColumn("rsrq_roll_mean_1h", F.avg("rsrq").over(w))
        .withColumn("cnt_roll_1h", F.count("*").over(w))
        .withColumn("rsrp_z", (F.col("rsrp") - F.col("rsrp_roll_mean_1h"))/F.stddev("rsrp").over(w))
    )

    # Replace inf/nan
    for c in ["rsrp_z","rsrp_roll_mean_1h","rsrq_roll_mean_1h"]:
        df = df.withColumn(c, F.when(F.isnan(F.col(c)) | F.col(c).isNull(), 0.0).otherwise(F.col(c)))

    # Final Silver selection
    final_cols = ["timestamp","ingest_date","region","tower_id","device_id","lat","lon",
                  "rsrp","rsrq","freq_mhz","pci","bandwidth_mhz",
                  "hour","dow","sin_hour","cos_hour",
                  "rsrp_roll_mean_1h","rsrq_roll_mean_1h","cnt_roll_1h","rsrp_z"]

    (df.select(*final_cols)
       .repartition("ingest_date","region")     # good write parallelism
       .write
       .format("delta")
       .mode("overwrite")
       .partitionBy("ingest_date","region")
       .save(delta_path(conf, "silver")))

if __name__ == "__main__":
    main()
