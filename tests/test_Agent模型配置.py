import unittest
from unittest.mock import patch

from fpn_agent.真实运行 import real_config


class AgentModelTests(unittest.TestCase):
    def test_missing_key_does_not_read_other_projects(self):
        with patch("fpn_agent.真实运行.load_model_env", return_value={}) as loader:
            with self.assertRaises(ValueError):
                real_config()
        self.assertEqual(loader.call_count, 1)

    def test_own_key_can_keep_default_flash(self):
        with patch("fpn_agent.真实运行.load_model_env", return_value={"AGENT_MODEL_API_KEY": "test-only-key"}) as loader:
            config = real_config()
        self.assertEqual(config["AGENT_MODEL_NAME"], "qwen3.8-flash")
        self.assertEqual(loader.call_count, 1)

    def test_max_override_stops_before_request(self):
        with patch("fpn_agent.真实运行.load_model_env", return_value={"AGENT_MODEL_API_KEY": "test-only-key", "AGENT_MODEL_NAME": "qwen3.8-max-0902"}):
            with self.assertRaises(ValueError):
                real_config()

    def test_explicit_flash_endpoint_override(self):
        with patch("fpn_agent.真实运行.load_model_env", return_value={"AGENT_MODEL_API_KEY": "test-only-key", "AGENT_MODEL_NAME": "qwen-flash", "AGENT_MODEL_BASE_URL": "https://example.invalid/v1"}):
            config = real_config()
        self.assertEqual(config["AGENT_MODEL_NAME"], "qwen-flash")
        self.assertEqual(config["AGENT_MODEL_BASE_URL"], "https://example.invalid/v1")
