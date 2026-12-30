"""Ingest replay labels and update the forecast after each complete 14-day block."""
from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, task

from monitor import task_failed


@dag(
    dag_id="gloelecload_daily",
    schedule="10 17 * * *",  # 17:10 UTC = 00:10 Asia/Ho_Chi_Minh
    start_date=datetime(2025, 6, 9, tzinfo=timezone.utc),
    catchup=False,
    is_paused_upon_creation=False,
    max_active_runs=1,
    default_args={"on_failure_callback": task_failed},
    tags=["germany", "gloelecload", "local"],
)
def gloelecload_daily():
    @task(retries=3, retry_delay=timedelta(minutes=2), execution_timeout=timedelta(minutes=5))
    def ingest():
        from replay_load import sync

        return sync()

    @task(retries=2, retry_delay=timedelta(minutes=3), execution_timeout=timedelta(minutes=95))
    def forecast_and_retrain():
        from run_training import update_models

        return update_models()

    @task(retries=1, retry_delay=timedelta(minutes=1), execution_timeout=timedelta(minutes=2))
    def check_health():
        from monitor import check

        return check()

    ingest() >> forecast_and_retrain() >> check_health()


gloelecload_daily()
