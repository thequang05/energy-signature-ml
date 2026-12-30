import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests

import monitor


@patch("monitor.requests.post")
class MonitorTests(unittest.TestCase):
    def reply(self, *levels):
        checks = [{"name": l, "label": l, "level": l, "message": "m"} for l in levels]
        status = next(l for l in ("error", "warning", "ok") if l in levels)
        return patch("monitor.requests.get", return_value=SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"status": status, "checks": checks}))

    @patch.dict(os.environ, {"ALERT_WEBHOOK_URL": "https://hooks.example.com/x"})
    def test_levels(self, post):
        with self.reply("ok", "ok"):
            self.assertEqual(monitor.check(), "ok")
        post.assert_not_called()
        with self.reply("ok", "warning"):
            monitor.check()
        self.assertIn("text", post.call_args.kwargs["json"])
        post.reset_mock()
        # The failure callback reports errors, so check() must not send them twice.
        with self.reply("error", "warning"), self.assertRaises(RuntimeError):
            monitor.check()
        post.assert_not_called()

    def test_no_webhook_and_discord_field(self, post):
        with patch.dict(os.environ, {"ALERT_WEBHOOK_URL": ""}):
            self.assertFalse(monitor.send("x"))
        post.assert_not_called()
        with patch.dict(os.environ, {"ALERT_WEBHOOK_URL": "https://discord.com/api/webhooks/1/secret"}):
            monitor.send("x")
        self.assertEqual(post.call_args.kwargs["json"], {"content": "x"})

    @patch.dict(os.environ, {"ALERT_WEBHOOK_URL": "https://hooks.example.com/secret"})
    @patch("builtins.print")
    def test_unreachable_webhook_is_harmless_and_not_leaked(self, output, post):
        post.side_effect = requests.ConnectionError("https://hooks.example.com/secret")
        monitor.task_failed({"task_instance": SimpleNamespace(dag_id="d", task_id="t"), "exception": ValueError("e")})
        self.assertNotIn("secret", str(output.call_args))


if __name__ == "__main__":
    unittest.main()
