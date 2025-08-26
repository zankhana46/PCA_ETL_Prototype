-- Flatten first 10 PCs for downstream (BI/ML-friendly)
CREATE OR REPLACE VIEW telco_gold_pca_flat AS
SELECT
  timestamp, ingest_date, region, tower_id, device_id,
  pca_features[0]  AS pc1,
  pca_features[1]  AS pc2,
  pca_features[2]  AS pc3,
  pca_features[3]  AS pc4,
  pca_features[4]  AS pc5,
  pca_features[5]  AS pc6,
  pca_features[6]  AS pc7,
  pca_features[7]  AS pc8,
  pca_features[8]  AS pc9,
  pca_features[9]  AS pc10
FROM telco_gold_pca;