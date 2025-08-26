# Daily airflow orchestration
# “We orchestrated with Airflow. Failures triggered retries & alerts. 
# Jobs were idempotent because we wrote to partitioned Delta paths with dynamic overwrite.”

from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator

default_args = {
    "owner": "data-eng",
    "depends_on_past": False,
    "email_on_failure": True,
    "email": ["alerts@company.com"],
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="jio_etl_pca_daily",
    start_date=datetime(2025, 1, 1),
    schedule_interval="0 2 * * *",  # 2 AM UTC daily
    catchup=False,
    default_args=default_args,
    max_active_runs=1,
    tags=["etl","pca","telco"],
) as dag:

    bronze = SparkSubmitOperator(
        task_id="bronze_ingest_kafka",
        application="/opt/jobs/bronze_ingest_kafka.py",
        name="bronze_ingest_kafka",
        application_args=[],
        conf={"spark.executor.instances": "20"}
    )

    silver = SparkSubmitOperator(
        task_id="silver_transform",
        application="/opt/jobs/silver_transform.py",
        name="silver_transform"
    )

    gold = SparkSubmitOperator(
        task_id="gold_pca",
        application="/opt/jobs/gold_pca_ml.py",   # switch to gold_pca_svd.py if needed
        name="gold_pca"
    )

    bronze >> silver >> gold
