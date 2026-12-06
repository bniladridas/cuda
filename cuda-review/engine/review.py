#!/usr/bin/env python3
"""Run the existing bounded reviewer in read-only mode for CUDA Review."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "rebase-agent" / "engine"
sys.path.insert(0, str(ENGINE))

import repair_agent  # noqa: E402


PROVIDERS = {
    "openrouter": {
        "url": repair_agent.URL,
        "key_env": "OPENROUTER_API_KEY",
        "header": "Authorization",
        "prefix": "Bearer ",
        "include_provider_policy": True,
        "name": "OpenRouter",
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "key_env": "GEMINI_API_KEY",
        "header": "Authorization",
        "prefix": "Bearer ",
        "include_provider_policy": False,
        "name": "Gemini Developer API",
    },
}
RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504, 529}


def _is_workspace_budget_limit(error_body):
    """Identify an intentional workspace spending cap without bypassing it."""
    try:
        payload = json.loads(error_body)
    except json.JSONDecodeError:
        payload = error_body

    parts = []

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                parts.append(str(key))
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, str):
            parts.append(value)

    collect(payload)
    details = " ".join(parts).lower().replace("_", " ").replace("-", " ")
    return (
        ("workspace" in details and "budget" in details)
        or ("budget" in details and "exceed" in details)
        or "spend limit" in details
        or "spending limit" in details
    )


class ProviderRequestError(repair_agent.AgentError):
    """A provider request failed, with a safe indication of failover eligibility."""

    def __init__(self, provider, message, retryable=False):
        super().__init__(provider + ": " + message)
        self.retryable = retryable


class CUDAReviewAgent(repair_agent.Agent):
    """Apply CUDA-specific review guidance and bounded provider failover."""

    def configure_providers(self, providers, automatic):
        self.providers = providers
        self.automatic_provider_selection = automatic
        self.active_provider = None
        self.last_provider = None
        self.last_model = None

    def call_model(self, messages):
        focus = (
            " CUDA-specific review focus when relevant: verify memory bounds and address spaces, "
            "race freedom, synchronization and atomics, stream/event ordering, launch dimensions, "
            "grid-stride coverage, asynchronous error handling, alignment and aliasing, integer "
            "overflow, reduction numerical behavior, and host/device compilation compatibility. "
            "For automation changes, inspect workflow permissions, untrusted PR data handling, "
            "secret isolation, idempotency, stale-SHA checks, and validation of model output. "
            "Never describe CPU-only checks as GPU validation."
        )
        if focus not in messages[0]["content"]:
            messages[0]["content"] += focus

        ordered = list(self.providers)
        if self.active_provider in self.providers:
            ordered.remove(self.active_provider)
            ordered.insert(0, self.active_provider)

        failures = []
        for provider_name in ordered:
            provider = self.providers[provider_name]
            token = os.environ.get(provider["key_env"])
            if not token:
                failures.append(provider_name + ": missing " + provider["key_env"])
                continue

            for model in provider["models"]:
                payload = {
                    "model": model,
                    "messages": messages,
                    "tools": self.tools(),
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "max_tokens": 5000,
                    "temperature": 0,
                }
                if provider["include_provider_policy"]:
                    payload["provider"] = {"data_collection": "deny"}
                request = urllib.request.Request(
                    provider["url"],
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        provider["header"]: provider["prefix"] + token,
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://github.com/" + os.environ.get("GITHUB_REPOSITORY", ""),
                        "X-Title": "CUDA PR review agent",
                    },
                )
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        data = json.loads(response.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    error_body = exc.read(2048).decode("utf-8", errors="replace").lower()
                    quota_terms = (
                        "quota",
                        "rate limit",
                        "rate_limit",
                        "resource_exhausted",
                        "credits exhausted",
                        "insufficient credits",
                    )
                    workspace_budget_limit = exc.code == 403 and _is_workspace_budget_limit(error_body)
                    if workspace_budget_limit:
                        raise ProviderRequestError(
                            provider_name,
                            "HTTP 403 workspace budget limit; refusing automatic failover to avoid bypassing "
                            "the configured spending control",
                            retryable=False,
                        ) from exc
                    quota_response = exc.code in {402, 403} and any(term in error_body for term in quota_terms)
                    retryable = exc.code in RETRYABLE_HTTP_CODES or quota_response
                    failures.append(
                        "%s/%s: HTTP %s%s"
                        % (provider_name, model, exc.code, " (failover eligible)" if retryable else "")
                    )
                    if exc.code == 404:
                        continue
                    if retryable and self.automatic_provider_selection:
                        break
                    raise ProviderRequestError(
                        provider_name,
                        "HTTP %s; refusing unsafe retry" % exc.code,
                        retryable=False,
                    ) from exc
                except OSError as exc:
                    failures.append("%s/%s: temporary transport failure" % (provider_name, model))
                    if self.automatic_provider_selection:
                        break
                    raise ProviderRequestError(provider_name, "temporary transport failure") from exc
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise repair_agent.AgentError(provider_name + " returned invalid JSON") from exc

                choice = (data.get("choices") or [{}])[0]
                if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
                    raise repair_agent.AgentError(provider_name + " returned no assistant message")
                self.active_provider = provider_name
                self.last_provider = provider_name
                self.last_model = data.get("model") or model
                return choice["message"], data.get("usage") or {}, self.last_model

            if not self.automatic_provider_selection:
                break

        raise repair_agent.AgentError("all configured CUDA Review providers failed: " + "; ".join(failures))


def _model_list(value, provider_name):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise SystemExit(provider_name + " must have at least one configured model")
    models = []
    for model in value:
        if not isinstance(model, str) or not model.strip() or len(model.strip()) > 200:
            raise SystemExit(provider_name + " contains an invalid model identifier")
        if model.strip() not in models:
            models.append(model.strip())
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--diff", required=True)
    parser.add_argument("--files", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    config_path = Path(__file__).resolve().parents[2] / ".github" / "cuda-review.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    provider_setting = (
        (os.environ.get("CUDA_REVIEW_PROVIDER") or config.get("default_provider", "auto")).strip().lower()
    )
    if provider_setting not in {"auto", *PROVIDERS}:
        raise SystemExit("CUDA_REVIEW_PROVIDER must be auto, openrouter, or gemini")
    automatic = provider_setting == "auto"
    provider_order = list(PROVIDERS) if automatic else [provider_setting]

    configured = {}
    for name in provider_order:
        provider_config = config.get("providers", {}).get(name, {})
        fallback_key = "default_model" if name == "openrouter" else "gemini_model"
        raw_models = provider_config.get("models", config.get(fallback_key))
        models = _model_list(raw_models, name + " models")
        if name == provider_order[0] and os.environ.get("CUDA_REVIEW_MODEL"):
            override = os.environ["CUDA_REVIEW_MODEL"].strip()
            if not override or len(override) > 200:
                raise SystemExit("CUDA_REVIEW_MODEL must be a non-empty model identifier")
            models = [override]
        elif name == "openrouter" and os.environ.get("OPENROUTER_MODEL"):
            override = os.environ["OPENROUTER_MODEL"].strip()
            if not override or len(override) > 200:
                raise SystemExit("OPENROUTER_MODEL must be a non-empty model identifier")
            models = [override]
        configured[name] = {**PROVIDERS[name], "models": models}

    max_diff_bytes = config.get("max_diff_bytes", 180000)
    if not isinstance(max_diff_bytes, int) or isinstance(max_diff_bytes, bool) or not 1 <= max_diff_bytes <= 180000:
        raise SystemExit("max_diff_bytes must be between 1 and 180000")
    repair_agent.MAX_DIFF_BYTES = max_diff_bytes

    try:
        agent = CUDAReviewAgent(
            Path(args.source),
            Path(args.diff),
            Path(args.report),
            allow_patch=False,
            files_path=args.files,
        )
        agent.configure_providers(configured, automatic)
        report = agent.run()
        report["provider"] = agent.last_provider
        report["model"] = agent.last_model
        Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, repair_agent.AgentError) as exc:
        print("cuda-review: " + str(exc), file=sys.stderr)
        raise SystemExit(1) from exc

    print(
        "Reviewed %d changed files with %s / %s; %d finding(s)."
        % (len(report["changed_files"]), report["provider"], report["model"], len(report["findings"]))
    )


if __name__ == "__main__":
    main()
