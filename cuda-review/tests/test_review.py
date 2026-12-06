"""Offline tests for CUDA Review provider selection and transport."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cuda-review" / "engine"))
sys.path.insert(0, str(ROOT / "rebase-agent" / "engine"))

import repair_agent
import review


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


class CUDAReviewProviderTests(unittest.TestCase):
    def setUp(self):
        self.original_model = repair_agent.MODEL
        self.agent = review.CUDAReviewAgent.__new__(review.CUDAReviewAgent)
        self.agent.allow_patch = False
        self.agent.API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        self.agent.API_KEY_ENV = "GEMINI_API_KEY"
        self.agent.API_KEY_HEADER = "Authorization"
        self.agent.API_KEY_PREFIX = "Bearer "
        self.agent.INCLUDE_PROVIDER_POLICY = False
        self.agent.PROVIDER_NAME = "Gemini Developer API"

    def tearDown(self):
        repair_agent.MODEL = self.original_model

    def test_gemini_request_uses_direct_endpoint_and_key(self):
        response = FakeResponse(
            {
                "choices": [{"message": {"role": "assistant", "tool_calls": []}}],
                "usage": {"total_tokens": 12},
                "model": "gemini-3.8-flash",
            }
        )
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key"}, clear=True):
            with mock.patch("repair_agent.urllib.request.urlopen", return_value=response) as urlopen:
                message, usage, model = self.agent.call_model([{"role": "user", "content": "Review"}])

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, self.agent.API_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-gemini-key")
        self.assertEqual(payload["model"], repair_agent.MODEL)
        self.assertNotIn("provider", payload)
        self.assertIn("tools", payload)
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(usage["total_tokens"], 12)
        self.assertEqual(model, "gemini-3.8-flash")

    def test_openrouter_transport_keeps_default_provider_policy(self):
        self.agent.API_URL = "https://openrouter.ai/api/v1/chat/completions"
        self.agent.API_KEY_ENV = "OPENROUTER_API_KEY"
        self.agent.INCLUDE_PROVIDER_POLICY = True
        self.agent.PROVIDER_NAME = "OpenRouter"
        response = FakeResponse(
            {
                "choices": [{"message": {"role": "assistant"}}],
                "usage": {"total_tokens": 3, "cost": 0},
                "model": "openrouter/free",
            }
        )
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-openrouter-key"}, clear=True):
            with mock.patch("repair_agent.urllib.request.urlopen", return_value=response) as urlopen:
                self.agent.call_model([{"role": "user", "content": "Review"}])
        payload = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["provider"], {"data_collection": "deny"})
        self.assertEqual(urlopen.call_args.args[0].get_header("Authorization"), "Bearer test-openrouter-key")

    def test_missing_selected_provider_key_fails_closed(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(repair_agent.AgentError, "GEMINI_API_KEY is required"):
                self.agent.call_model([{"role": "user", "content": "Review"}])

    def test_provider_response_without_assistant_message_is_rejected(self):
        response = FakeResponse({"choices": [{}]})
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key"}, clear=True):
            with mock.patch("repair_agent.urllib.request.urlopen", return_value=response):
                with self.assertRaisesRegex(repair_agent.AgentError, "no assistant message"):
                    self.agent.call_model([{"role": "user", "content": "Review"}])


if __name__ == "__main__":
    unittest.main()
