"""Alerts raised by the DAG. Without ALERT_WEBHOOK_URL, problems still show in Airflow and on the dashboard."""
import os
from urllib.parse import urlsplit

import requests

CHECKS = "http://dashboard:8000/v1/checks"


def send(text):
    """Never raises, so an unreachable webhook cannot hide or cause a pipeline failure."""
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if not url:
        return False
    host = urlsplit(url).hostname or ""
    field = "content" if host.endswith(("discord.com", "discordapp.com")) else "text"
    try:
        requests.post(url, json={field: text}, timeout=10).raise_for_status()
        return True
    except requests.RequestException as error:
        # The URL is a secret, so report only the kind of error.
        print(f"Alert not delivered: {type(error).__name__}")
        return False


def task_failed(context):
    """Airflow calls this once, after the last retry."""
    task = context["task_instance"]
    error = str(context.get("exception") or "")[:300]
    send(f"❌ Pipeline phụ tải Đức: {task.dag_id} / {task.task_id} bị lỗi. {error}")


def check():
    """Fail the task on errors. Warnings are sent but do not fail it."""
    response = requests.get(CHECKS, params={"after_run": "true"}, timeout=20)
    response.raise_for_status()
    result = response.json()
    problems = [c for c in result["checks"] if c["level"] != "ok"]
    summary = "\n".join(f"{c['label']}: {c['message']}" for c in problems)
    if result["status"] == "error":
        raise RuntimeError(summary)
    if problems:
        send(f"⚠️ Pipeline phụ tải Đức\n{summary}")
    return summary or "ok"
