# jobs/gold_pca_incremental.py (illustrative)
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
import joblib, os
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import IncrementalPCA

MODEL_DIR = "s3://jio-data/models/ipca"   # or hdfs path
MODEL_SCALER = f"{MODEL_DIR}/scaler.pkl"
MODEL_IPCA   = f"{MODEL_DIR}/ipca.pkl"

K = 50
BATCH_SIZE = 100_000     # tune based on memory

def load_or_init_models():
    if os.path.exists(MODEL_SCALER) and os.path.exists(MODEL_IPCA):
        scaler = joblib.load(MODEL_SCALER)
        ipca   = joblib.load(MODEL_IPCA)
    else:
        scaler = StandardScaler(with_mean=True, with_std=True)
        ipca   = IncrementalPCA(n_components=K, batch_size=4096)
    return scaler, ipca

def save_models(scaler, ipca):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, MODEL_SCALER)
    joblib.dump(ipca,   MODEL_IPCA)

def foreach_batch(df, batch_id):
    # 1) Collect a manageable batch to driver or iterate in chunks.
    #    Alternative: use df.toLocalIterator() over Pandas partitions.
    pdf = df.toPandas()

    # 2) Extract feature matrix
    X = np.stack(pdf["features"].apply(lambda v: np.array(v)).values)

    # 3) Load models
    scaler, ipca = load_or_init_models()

    # 4) Fit/update scaler incrementally
    #    StandardScaler in sklearn doesn't have partial_fit for dense by default;
    #    use 'partial_fit' on a variant or prefit scaler with running stats that you maintain.
    #    For demo, fit on the batch (ok if batches are large and you store running stats yourself).
    scaler.partial_fit(X)  # if using a partial-fit capable scaler; else maintain running mean/var

    Xs = scaler.transform(X)

    # 5) Incremental PCA update
    ipca.partial_fit(Xs)

    # 6) Project batch to PCs
    Z = ipca.transform(Xs)  # (n_batch, K)

    # 7) Save updated models
    save_models(scaler, ipca)

    # 8) Write scores back as a Spark DF
    pdf["pca_features"] = list(Z)
    out = spark.createDataFrame(pdf.drop(columns=["features"])) \
               .withColumn("pca_features", F.array([F.col("pca_features")[i] for i in range(K)]))

    (out
      .write
      .format("delta")
      .mode("append")
      .partitionBy("ingest_date","region")
      .save("s3://jio-data/delta/gold/pca_features"))

if __name__ == "__main__":
    spark = (SparkSession.builder
             .appName("gold_pca_incremental")
             .config("spark.sql.adaptive.enabled","true")
             .getOrCreate())

    # Build features with Spark (same as batch): assemble numeric columns -> "features"
    feature_cols = ["rsrp","rsrq","freq_mhz","pci","bandwidth_mhz",
                    "sin_hour","cos_hour","rsrp_roll_mean_1h","rsrq_roll_mean_1h",
                    "cnt_roll_1h","rsrp_z","lat","lon"]

    silver = spark.readStream.format("delta").load("s3://jio-data/delta/silver")

    from pyspark.ml.feature import VectorAssembler
    vec = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="keep")
    feats = vec.transform(silver)

    (feats
      .writeStream
      .foreachBatch(foreach_batch)
      .option("checkpointLocation", "s3://jio-data/delta/checkpoints/ipca")
      .start()
      .awaitTermination())
