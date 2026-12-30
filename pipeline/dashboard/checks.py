"""Health rules. Pure functions of stored results and the clock, so they work even when Airflow is down."""
from datetime import timedelta
from zoneinfo import ZoneInfo

VIETNAM = ZoneInfo("Asia/Ho_Chi_Minh")
PERIOD = 14  # Same as biweekly.PERIOD in the trainer.
# The DAG starts at 00:10 and may retrain, so yesterday's state is acceptable until 02:10.
GRACE = timedelta(hours=2, minutes=10)
# 95th percentiles of XGB-14 over the 130 test days of notebook 08.
DAILY_LIMIT_MW = 2751
WEEKLY_LIMIT_MW = 2033


def mw(value):
    return f"{value:,.0f} MW".replace(",", ".")


def evaluate(state, now, after_run=False):
    """state: launch, total_days, scored_days, complete_hours, forecast_days (by role), official_mae, cycles."""
    local = now.astimezone(VIETNAM)
    released = max(0, min(state["total_days"], (local.date() - state["launch"]).days + 1))
    since_midnight = timedelta(hours=local.hour, minutes=local.minute)
    waiting = not after_run and since_midnight < GRACE and (local.date() - state["launch"]).days < state["total_days"]
    due = max(0, released - 1) if waiting else released
    scored, results = state["scored_days"], []

    def add(name, label, level, message):
        results.append({"name": name, "label": label, "level": level, "message": message})

    behind = due - scored
    add("freshness", "Cập nhật hằng ngày", "error" if behind > 0 else "ok",
        f"Chậm {behind} ngày. Mở Airflow để xem lần chạy gần nhất." if behind > 0 else f"Đã chấm {scored}/{state['total_days']} ngày.")

    missing = scored * 24 - state["complete_hours"]
    add("completeness", "Dữ liệu đầy đủ", "error" if missing > 0 else "ok",
        f"Thiếu {missing} giờ trong các ngày đã chấm." if missing > 0 else f"Đủ {scored * 24} giờ.")

    # One forecast beyond the scored days, until the replay ends.
    expected = min(scored + 1, state["total_days"]) if scored else 0
    official, shadow = (state["forecast_days"].get(role, 0) for role in ("official", "shadow"))
    if official < expected:
        add("forecast", "Dự báo ngày kế tiếp", "error", "Thiếu dự báo chính thức.")
    elif shadow < expected:
        add("forecast", "Dự báo ngày kế tiếp", "warning", "Thiếu dự báo theo dõi. Bản chính thức vẫn đủ.")
    else:
        add("forecast", "Dự báo ngày kế tiếp", "ok", "Đủ cả hai mô hình." if expected else "Chưa đến ngày đầu tiên.")

    errors = state["official_mae"]
    week = sum(errors[-7:]) / 7 if len(errors) >= 7 else None
    if errors and errors[-1] > DAILY_LIMIT_MW:
        add("accuracy", "Sai số dự báo", "warning", f"MAE ngày gần nhất {mw(errors[-1])}, vượt {mw(DAILY_LIMIT_MW)}.")
    elif week is not None and week > WEEKLY_LIMIT_MW:
        add("accuracy", "Sai số dự báo", "warning", f"MAE trung bình 7 ngày {mw(week)}, vượt {mw(WEEKLY_LIMIT_MW)}.")
    else:
        add("accuracy", "Sai số dự báo", "ok", f"MAE ngày gần nhất {mw(errors[-1])}." if errors else "Chưa có ngày nào được chấm.")

    absent = [f"day_{d:02d}" for d in range(PERIOD, scored + 1, PERIOD) if f"day_{d:02d}" not in state["cycles"]]
    add("retraining", "Huấn luyện lại", "error" if absent else "ok",
        f"Chưa có kết quả kỳ {', '.join(absent)}." if absent else f"Đã xong {scored // PERIOD} kỳ, không có kỳ nào bị lỡ.")

    levels = {r["level"] for r in results}
    return {"status": next(level for level in ("error", "warning", "ok") if level in levels),
            "checked_at": local.isoformat(timespec="seconds"), "checks": results}
