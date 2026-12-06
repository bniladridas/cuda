"""Offline tests for CUDA Review provider selection and failover."""

import io
import json
import os
import sys
import unittest
import urllib.error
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


def provider(name, models):
    selected = review.PROVIDERS[name]
    return {**selected, "models": models}


class CUDAReviewProviderTests(unittest.TestCase):
    def setUp(self):
        self.agent = review.CUDAReviewAgent.__new__(review.CUDAReviewAgent)
        self.agent.allow_patch = False
        self.agent.configure_providers(
            {
                "openrouter": provider("openrouter", ["openrouter/free"]),
                "gemini": provider("gemini", ["gemini-3.8-flash"]),
            },
            automatic=True,
        )

    def response(self, model):
        return FakeResponse(
            {
                "choices": [{"message": {"role": "assistant", "tool_calls": []}}],
                "usage": {"total_tokens": 12},
                "model": model,
            }
        )

    def test_openrouter_is_primary_and_uses_provider_policy(self):
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch(
                "repair_agent.urllib.request.urlopen", return_value=self.response("openrouter/free")
            ) as urlopen:
                message, usage, model = self.agent.call_model([{"role": "user", "content": "Review"}])

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, review.PROVIDERS["openrouter"]["url"])
        self.assertEqual(request.get_header("Authorization"), "Bearer test-openrouter-key")
        self.assertEqual(payload["provider"], {"data_collection": "deny"})
        self.assertEqual(payload["model"], "openrouter/free")
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(usage["total_tokens"], 12)
        self.assertEqual(model, "openrouter/free")
        self.assertEqual(self.agent.last_provider, "openrouter")

    def test_quota_exhaustion_fails_over_to_gemini(self):
        quota_error = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"], 429, "quota", {}, io.BytesIO(b"quota exceeded")
        )
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch(
                "repair_agent.urllib.request.urlopen",
                side_effect=[quota_error, self.response("gemini-3.8-flash")],
            ) as urlopen:
                message, usage, model = self.agent.call_model([{"role": "user", "content": "Review"}])

        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(urlopen.call_args_list[1].args[0].full_url, review.PROVIDERS["gemini"]["url"])
        self.assertNotIn("provider", json.loads(urlopen.call_args_list[1].args[0].data.decode("utf-8")))
        self.assertEqual(model, "gemini-3.8-flash")
        self.assertEqual(self.agent.last_provider, "gemini")
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(usage["total_tokens"], 12)

    def test_unavailable_model_tries_next_configured_model(self):
        missing_model = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"], 404, "model not found", {}, io.BytesIO(b"model not found")
        )
        self.agent.configure_providers(
            {
                "openrouter": provider("openrouter", ["unavailable-model", "openrouter/free"]),
                "gemini": provider("gemini", ["gemini-3.8-flash"]),
            },
            automatic=True,
        )
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-openrouter-key"}, clear=True):
            with mock.patch(
                "repair_agent.urllib.request.urlopen",
                side_effect=[missing_model, self.response("openrouter/free")],
            ) as urlopen:
                self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(self.agent.last_provider, "openrouter")
        self.assertEqual(
            json.loads(urlopen.call_args_list[1].args[0].data.decode("utf-8"))["model"],
            "openrouter/free",
        )

    def test_quota_specific_forbidden_response_fails_over(self):
        quota_error = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"],
            403,
            "quota exceeded",
            {},
            io.BytesIO(b'{"error":{"message":"quota exceeded"}}'),
        )
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch(
                "repair_agent.urllib.request.urlopen",
                side_effect=[quota_error, self.response("gemini-3.8-flash")],
            ) as urlopen:
                self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(self.agent.last_provider, "gemini")

    def test_openrouter_overload_529_fails_over_to_gemini(self):
        overload_error = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"], 529, "overloaded", {}, io.BytesIO(b"upstream overloaded")
        )
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch(
                "repair_agent.urllib.request.urlopen",
                side_effect=[overload_error, self.response("gemini-3.8-flash")],
            ) as urlopen:
                self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(urlopen.call_args_list[1].args[0].full_url, review.PROVIDERS["gemini"]["url"])
        self.assertEqual(self.agent.last_provider, "gemini")

    def test_workspace_budget_403_does_not_bypass_spending_control(self):
        budget_error = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"],
            403,
            "workspace budget exceeded",
            {},
            io.BytesIO(
                b'{"error":{"code":"workspace_budget_exceeded",'
                b'"message":"The workspace budget has been exceeded"}}'
            ),
        )
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch("repair_agent.urllib.request.urlopen", side_effect=budget_error) as urlopen:
                with self.assertRaisesRegex(repair_agent.AgentError, "workspace budget limit"):
                    self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 1)

    def test_temporary_server_error_fails_over(self):
        server_error = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"], 503, "unavailable", {}, io.BytesIO(b"unavailable")
        )
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch(
                "repair_agent.urllib.request.urlopen",
                side_effect=[server_error, self.response("gemini-3.8-flash")],
            ) as urlopen:
                self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(self.agent.last_provider, "gemini")

    def test_successful_failover_provider_is_preferred_for_later_turns(self):
        quota_error = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"], 429, "quota", {}, io.BytesIO(b"quota exceeded")
        )
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "test-openrouter-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch(
                "repair_agent.urllib.request.urlopen",
                side_effect=[
                    quota_error,
                    self.response("gemini-3.8-flash"),
                    self.response("gemini-3.8-flash"),
                ],
            ) as urlopen:
                self.agent.call_model([{"role": "user", "content": "First turn"}])
                self.agent.call_model([{"role": "user", "content": "Second turn"}])
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(
            urlopen.call_args_list[2].args[0].full_url,
            review.PROVIDERS["gemini"]["url"],
        )

    def test_missing_primary_key_uses_available_secondary_provider(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key"}, clear=True):
            with mock.patch(
                "repair_agent.urllib.request.urlopen", return_value=self.response("gemini-3.8-flash")
            ) as urlopen:
                self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 1)
        self.assertEqual(self.agent.last_provider, "gemini")

    def test_authentication_error_does_not_fail_over(self):
        auth_error = urllib.error.HTTPError(
            review.PROVIDERS["openrouter"]["url"], 401, "unauthorized", {}, io.BytesIO(b"unauthorized")
        )
        with mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "bad-key", "GEMINI_API_KEY": "test-gemini-key"},
            clear=True,
        ):
            with mock.patch("repair_agent.urllib.request.urlopen", side_effect=auth_error) as urlopen:
                with self.assertRaisesRegex(repair_agent.AgentError, "HTTP 401"):
                    self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 1)

    def test_explicit_provider_selection_pins_provider(self):
        self.agent.configure_providers(
            {"gemini": provider("gemini", ["gemini-3.8-flash"])},
            automatic=False,
        )
        quota_error = urllib.error.HTTPError(
            review.PROVIDERS["gemini"]["url"], 429, "quota", {}, io.BytesIO(b"quota exceeded")
        )
        with mock.patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-gemini-key", "OPENROUTER_API_KEY": "test-openrouter-key"},
            clear=True,
        ):
            with mock.patch("repair_agent.urllib.request.urlopen", side_effect=quota_error) as urlopen:
                with self.assertRaisesRegex(repair_agent.AgentError, "HTTP 429"):
                    self.agent.call_model([{"role": "user", "content": "Review"}])
        self.assertEqual(urlopen.call_count, 1)

    def test_missing_all_provider_keys_fails_with_clear_message(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(repair_agent.AgentError, "all configured CUDA Review providers failed"):
                self.agent.call_model([{"role": "user", "content": "Review"}])

    def test_invalid_provider_response_is_rejected(self):
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-openrouter-key"}, clear=True):
            with mock.patch("repair_agent.urllib.request.urlopen", return_value=FakeResponse({"choices": [{}]})):
                with self.assertRaisesRegex(repair_agent.AgentError, "no assistant message"):
                    self.agent.call_model([{"role": "user", "content": "Review"}])


if __name__ == "__main__":
    unittest.main()
