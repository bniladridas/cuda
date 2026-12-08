import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.model_summary import (
    MAX_PROVIDER_RESPONSE_BYTES,
    ModelSummaryError,
    configured_provider,
    summarize_report,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.closed = False
        self.offset = 0
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False

    def read(self, size=-1):
        if size < 0:
            size = len(self.data) - self.offset
        chunk = self.data[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


class ModelSummaryTests(unittest.TestCase):
    def test_missing_configuration_disables_model(self):
        self.assertIsNone(configured_provider({}))
        result = summarize_report({}, environ={})
        self.assertFalse(result["enabled"])

    def test_http_endpoint_must_be_https(self):
        with self.assertRaises(ModelSummaryError):
            configured_provider(
                {
                    "STEWARD_MODEL_ENDPOINT": "http://localhost",
                    "STEWARD_MODEL_NAME": "model",
                    "STEWARD_MODEL_API_KEY": "secret",
                }
            )

    def test_non_object_provider_responses_raise_model_summary_error(self):
        env = {
            "STEWARD_MODEL_ENDPOINT": "https://example.invalid/v1/chat/completions",
            "STEWARD_MODEL_NAME": "configured-model",
            "STEWARD_MODEL_API_KEY": "secret",
        }
        for payload in ([], "unexpected", None, 42):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ModelSummaryError, "unsupported response"):
                    summarize_report({}, environ=env, opener=lambda request, timeout: FakeResponse(payload))

    def test_summary_is_advisory_and_has_no_authority(self):
        env = {
            "STEWARD_MODEL_ENDPOINT": "https://example.invalid/v1/chat/completions",
            "STEWARD_MODEL_NAME": "configured-model",
            "STEWARD_MODEL_API_KEY": "secret",
        }

        def opener(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(body["model"], "configured-model")
            return FakeResponse(
                {"id": "req_test_123", "choices": [{"message": {"content": "Evidence is incomplete."}}]}
            )

        result = summarize_report({"gpu": "skipped"}, environ=env, opener=opener)
        self.assertEqual(result["status"], "advisory")
        self.assertIsNone(result["authorization_source"])
        self.assertEqual(result["summary"], "Evidence is incomplete.")
        evidence = result["evidence"]
        self.assertEqual(evidence["kind"], "model_recommendation")
        self.assertEqual(evidence["model"], "configured-model")
        self.assertEqual(evidence["endpoint_host"], "example.invalid")
        self.assertEqual(evidence["request_id"], "req_test_123")
        self.assertEqual(len(evidence["input_report_sha256"]), 64)
        self.assertEqual(len(evidence["output_sha256"]), 64)
        self.assertTrue(evidence["advisory_only"])
        self.assertIsNone(evidence["authorization_source"])

    def test_missing_and_inaccurate_content_length_are_still_bounded(self):
        env = {
            "STEWARD_MODEL_ENDPOINT": "https://example.invalid/v1/chat/completions",
            "STEWARD_MODEL_NAME": "model",
            "STEWARD_MODEL_API_KEY": "secret",
        }
        for content_length in (None, "1"):
            with self.subTest(content_length=content_length):
                response = FakeResponse({"choices": [{"message": {"content": "ok"}}]})
                if content_length is not None:
                    response.headers["Content-Length"] = content_length
                result = summarize_report({}, environ=env, opener=lambda request, timeout: response)
                self.assertEqual(result["summary"], "ok")
                self.assertTrue(response.closed)

    def test_oversized_content_length_is_rejected_and_closed(self):
        env = {
            "STEWARD_MODEL_ENDPOINT": "https://example.invalid/v1/chat/completions",
            "STEWARD_MODEL_NAME": "model",
            "STEWARD_MODEL_API_KEY": "secret",
        }
        response = FakeResponse({"choices": [{"message": {"content": "ok"}}]})
        response.headers["Content-Length"] = str(MAX_PROVIDER_RESPONSE_BYTES + 1)
        with self.assertRaisesRegex(ModelSummaryError, "exceeds"):
            summarize_report({}, environ=env, opener=lambda request, timeout: response)
        self.assertTrue(response.closed)

    def test_oversized_response_is_rejected_and_closed(self):
        env = {
            "STEWARD_MODEL_ENDPOINT": "https://example.invalid/v1/chat/completions",
            "STEWARD_MODEL_NAME": "model",
            "STEWARD_MODEL_API_KEY": "secret",
        }
        response = FakeResponse(b"x" * (MAX_PROVIDER_RESPONSE_BYTES + 1))
        with self.assertRaisesRegex(ModelSummaryError, "exceeds"):
            summarize_report({}, environ=env, opener=lambda request, timeout: response)
        self.assertTrue(response.closed)


if __name__ == "__main__":
    unittest.main()
