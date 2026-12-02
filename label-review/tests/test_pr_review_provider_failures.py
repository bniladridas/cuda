import json
import os
import subprocess
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "label-review" / "engine"))
import pr_review


class ProviderFailureTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "known_labels": ["bug"],
            "milestones": [{"number": 4, "title": "Current"}],
            "title": "Example change",
            "body": "A representative pull request.",
            "files": [{"filename": "src/example.py"}],
            "diff": "diff --git a/src/example.py b/src/example.py\n+return True",
        }

    def test_github_api_timeout_fails_closed(self):
        with patch.object(
            pr_review.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(["gh", "api"], timeout=30),
        ) as request:
            with self.assertRaisesRegex(pr_review.ReviewError, "GitHub API request timed out"):
                pr_review.gh(["repos/owner/repo/pulls/12"])

        self.assertEqual(request.call_args.kwargs["timeout"], 30)

    def test_http_error_fails_closed_without_exposing_response_details(self):
        error = urllib.error.HTTPError(
            pr_review.URL,
            503,
            "provider unavailable",
            hdrs=None,
            fp=None,
        )
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-secret"}),
            patch.object(pr_review.urllib.request, "urlopen", side_effect=error),
        ):
            with self.assertRaisesRegex(pr_review.ReviewError, r"HTTP 503") as raised:
                pr_review.ask_model(self.data)

        self.assertNotIn("test-secret", str(raised.exception))
        self.assertNotIn("provider unavailable", str(raised.exception))

    def test_invalid_json_response_fails_closed(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"not-json"

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-secret"}),
            patch.object(pr_review.urllib.request, "urlopen", return_value=FakeResponse()) as request,
        ):
            with self.assertRaisesRegex(pr_review.ReviewError, "one same-model retry"):
                pr_review.ask_model(self.data)

        self.assertEqual(request.call_count, 2)

    def test_empty_choices_envelope_retries_once_and_accepts_valid_retry(self):
        answer = {
            "labels": ["bug"],
            "milestone": 4,
            "confidence": "high",
            "rationale": "The diff fixes the reported behavior.",
            "evidence": [{"file": "src/example.py", "quote": "+return True"}],
        }

        class FakeResponse:
            def __init__(self, body):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self.body

        responses = [
            FakeResponse(json.dumps({"choices": []}).encode()),
            FakeResponse(
                json.dumps(
                    {"choices": [{"message": {"content": json.dumps(answer)}}]}
                ).encode()
            ),
        ]

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-secret"}),
            patch.object(
                pr_review.urllib.request, "urlopen", side_effect=responses
            ) as request,
        ):
            result = pr_review.ask_model(self.data)

        self.assertEqual(result, answer)
        self.assertEqual(request.call_count, 2)
        first_payload = json.loads(request.call_args_list[0].args[0].data)
        retry_payload = json.loads(request.call_args_list[1].args[0].data)
        self.assertEqual(first_payload["model"], pr_review.MODEL)
        self.assertEqual(retry_payload["model"], pr_review.MODEL)
        self.assertEqual(retry_payload["response_format"], {"type": "json_object"})

    def test_repeated_empty_choices_envelope_fails_closed_after_one_retry(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": []}).encode()

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-secret"}),
            patch.object(
                pr_review.urllib.request, "urlopen", return_value=FakeResponse()
            ) as request,
        ):
            with self.assertRaisesRegex(
                pr_review.ReviewError, "remained malformed after one same-model retry"
            ):
                pr_review.ask_model(self.data)

        self.assertEqual(request.call_count, 2)


if __name__ == "__main__":
    unittest.main()
