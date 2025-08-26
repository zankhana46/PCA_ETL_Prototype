#Bronze: Kafka → Delta (raw append, partitioned)
#Streaming ingest keeps Bronze append-only.
# Partition by (ingest_date, region) → easy parallel reads later.

from pyspark.sql import functions as F, types as T
from utils import load_config, build_spark, delta_path, checkpoint_path

def main():
    conf = load_config()
    spark = build_spark("bronze_ingest_kafka", conf)

    # Raw schema after parsing Kafka payload (assume JSON messages)
    payload_schema = T.StructType([
        T.StructField("timestamp", T.TimestampType()),
        T.StructField("region", T.StringType()),
        T.StructField("tower_id", T.StringType()),
        T.StructField("device_id", T.StringType()),
        T.StructField("rsrp", T.DoubleType()),
        T.StructField("rsrq", T.DoubleType()),
        T.StructField("freq_mhz", T.DoubleType()),
        T.StructField("pci", T.IntegerType()),
        T.StructField("lat", T.DoubleType()),
        T.StructField("lon", T.DoubleType()),
        T.StructField("vendor", T.StringType()),
        T.StructField("bandwidth_mhz", T.DoubleType())
    ])

    df = (spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", conf["kafka"]["bootstrap_servers"])
        .option("subscribe", conf["kafka"]["topic"])
        .option("startingOffsets", conf["kafka"]["startingOffsets"])
        .option("maxOffsetsPerTrigger", conf["kafka"]["maxOffsetsPerTrigger"])
        .load())

    parsed = (df
        .select(F.from_json(F.col("value").cast("string"), payload_schema).alias("j"))
        .select("j.*")
        .withColumn("ingest_date", F.to_date("timestamp"))
        .withColumn("region", F.upper(F.col("region")))
    )

    query = (parsed
        .writeStream
        .format("delta")
        .option("checkpointLocation", checkpoint_path(conf, "bronze_ingest"))
        .outputMode("append")
        .partitionBy("ingest_date","region")
        .start(delta_path(conf, "bronze")))

    query.awaitTermination()

if __name__ == "__main__":
    main()
