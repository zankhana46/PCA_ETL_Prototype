# Spark ML Pipeline (StandardScaler + PCA)
# Fully distributed, no custom reducers, straightforward to explain in interviews.
# Spark handles the PCA SVD under the hood at scale.

from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA
from pyspark.ml import Pipeline
from pyspark.sql import functions as F
from utils import load_config, build_spark, delta_path

def main():
    conf = load_config()
    spark = build_spark("gold_pca_ml", conf)

    silver = spark.read.format("delta").load(delta_path(conf, "silver"))

    # Features for PCA (choose numeric features only)
    feature_cols = [
        "rsrp","rsrq","freq_mhz","pci","bandwidth_mhz",
        "sin_hour","cos_hour","rsrp_roll_mean_1h","rsrq_roll_mean_1h",
        "cnt_roll_1h","rsrp_z","lat","lon"
    ]

    vec = VectorAssembler(inputCols=feature_cols, outputCol="features_raw", handleInvalid="keep")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
    pca = PCA(k=conf["pca"]["k_components"], inputCol="features", outputCol="pca_features")

    pipeline = Pipeline(stages=[vec, scaler, pca])
    model = pipeline.fit(silver)

    transformed = (model.transform(silver)
        .select("timestamp","ingest_date","region","tower_id","device_id","pca_features"))

    # Persist model and data
    (transformed
        .repartition("ingest_date","region")
        .write
        .format("delta")
        .mode("overwrite")
        .partitionBy("ingest_date","region")
        .save(delta_path(conf, "gold")))

    # Optional: save PCA components/metadata for ML consumers
    pca_model = model.stages[-1]
    components = pca_model.pc.toArray()    # numpy array (k x d)
    explained_variance = pca_model.explainedVariance.toArray()

    # Log top-10 explained variance to driver logs
    print("Explained variance (top 10):", explained_variance[:10])

if __name__ == "__main__":
    main()
