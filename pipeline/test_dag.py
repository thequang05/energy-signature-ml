"""Loads the real DAG file inside the Airflow image."""
import importlib.util
import os
import unittest
from datetime import timedelta
from pathlib import Path

DAG_FILE = Path(os.environ.get("DAG_FILE", Path(__file__).parents[1] / "dags/gloelecload_daily.py"))


@unittest.skipUnless(importlib.util.find_spec("airflow"), "requires Airflow")
class DagTests(unittest.TestCase):
    def test_schedule_order_and_alerts(self):
        spec = importlib.util.spec_from_file_location("daily", DAG_FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from airflow.sdk import DAG
        dag = module.gloelecload_daily()
        self.assertIsInstance(dag, DAG)
        self.assertEqual(dag.schedule, "10 17 * * *")
        self.assertFalse(dag.catchup)
        order = {"ingest": {"forecast_and_retrain"}, "forecast_and_retrain": {"check_health"}, "check_health": set()}
        self.assertEqual({t.task_id: set(t.downstream_task_ids) for t in dag.tasks}, order)
        for task in dag.tasks:
            self.assertTrue(task.on_failure_callback)
        # Five models take minutes, so the retraining task must keep a long limit.
        self.assertGreater(dag.get_task("forecast_and_retrain").execution_timeout, timedelta(minutes=90))


if __name__ == "__main__":
    unittest.main()
