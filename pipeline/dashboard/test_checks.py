import unittest
from datetime import date, datetime

from checks import DAILY_LIMIT_MW, VIETNAM, WEEKLY_LIMIT_MW, evaluate


def state(scored=8, **changes):
    values = dict(launch=date(2026, 12, 23), total_days=31, scored_days=scored, complete_hours=scored * 24,
                  forecast_days={"official": min(31, scored + 1), "shadow": min(31, scored + 1)},
                  official_mae=[1500.] * scored, cycles=[f"day_{d}" for d in (14, 28) if d <= scored])
    return dict(values, **changes)


def at(day, hour=12, minute=0, month=12, year=2026):
    return datetime(year, month, day, hour, minute, tzinfo=VIETNAM)


class CheckTests(unittest.TestCase):
    def level(self, name, *args, **kwargs):
        result = evaluate(*args, **kwargs)
        return next(c["level"] for c in result["checks"] if c["name"] == name)

    def test_healthy(self):
        self.assertEqual(evaluate(state(), at(30))["status"], "ok")

    def test_missed_run_is_an_error_only_after_the_grace_period(self):
        self.assertEqual(self.level("freshness", state(8), at(31, 0, 5)), "ok")
        self.assertEqual(self.level("freshness", state(8), at(31, 2, 9)), "ok")
        self.assertEqual(self.level("freshness", state(8), at(31, 2, 10)), "error")
        # Two days behind is late even at midnight, and the DAG itself gets no grace.
        self.assertEqual(self.level("freshness", state(7), at(31, 0, 5)), "error")
        self.assertEqual(self.level("freshness", state(8), at(31, 0, 12), after_run=True), "error")

    def test_missing_hours_and_forecasts(self):
        self.assertEqual(self.level("completeness", state(complete_hours=191), at(30)), "error")
        self.assertEqual(self.level("forecast", state(forecast_days={"official": 8, "shadow": 9}), at(30)), "error")
        partial = evaluate(state(forecast_days={"official": 9, "shadow": 8}), at(30))
        self.assertEqual(partial["status"], "warning")

    def test_accuracy_limits(self):
        self.assertEqual(self.level("accuracy", state(official_mae=[1500.] * 7 + [DAILY_LIMIT_MW + 1]), at(30)), "warning")
        self.assertEqual(self.level("accuracy", state(official_mae=[WEEKLY_LIMIT_MW + 1.] * 8), at(30)), "warning")
        # Fewer than seven days is not enough for the weekly rule.
        self.assertEqual(self.level("accuracy", state(3, official_mae=[2500.] * 3), at(25)), "ok")

    def test_missed_retraining(self):
        self.assertEqual(self.level("retraining", state(14, cycles=[]), at(5, month=1, year=2027)), "error")
        self.assertEqual(self.level("retraining", state(28), at(19, month=1, year=2027)), "ok")

    def test_quiet_before_the_start_and_after_the_end(self):
        self.assertEqual(evaluate(state(0, forecast_days={}), at(22))["status"], "ok")
        self.assertEqual(evaluate(state(31), at(1, 0, 5, month=3, year=2027))["status"], "ok")
        self.assertEqual(self.level("freshness", state(30), at(1, 0, 5, month=3, year=2027)), "error")


if __name__ == "__main__":
    unittest.main()
