import yaml, os
from pyspark.sql import SparkSession

def load_config(path="../conf/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def build_spark(app_name: str, conf: dict):
    spark_builder = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", conf["spark"]["shuffle_partitions"])
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.parquet.mergeSchema", "false")
        .config("spark.databricks.delta.schema.autoMerge.enabled", "true")
    )
    if conf["spark"]["dynamic_allocation"]:
        spark_builder = spark_builder.config("spark.dynamicAllocation.enabled", "true")
    return spark_builder.getOrCreate()

def delta_path(conf, tier):
    return os.path.join(conf["storage"]["base_path"], conf["storage"][tier])

def checkpoint_path(conf, jobname):
    return os.path.join(conf["storage"]["base_path"], conf["storage"]["checkpoints"], jobname)

#If you’re not using Delta Lake, swap format("delta") with parquet and remove the autoMerge setting. Delta is ideal for petabyte-scale schema evolution, ACID, and time travel.