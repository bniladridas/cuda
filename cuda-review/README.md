# CUDA Review providers

CUDA Review selects a provider automatically by default. It tries OpenRouter first, then the Gemini Developer API when the first provider is unavailable.

## Automatic mode

Keep both Actions secrets configured:

- `OPENROUTER_API_KEY`
- `GEMINI_API_KEY`

When `CUDA_REVIEW_PROVIDER` is unset or set to `auto`, CUDA Review:

1. Uses the configured OpenRouter model list first.
2. Moves to Gemini if OpenRouter is missing its key, returns a quota/rate-limit response, returns a temporary server error, or cannot be reached.
3. Tries the next configured model when a provider returns HTTP 404 for a model.
4. Remembers the provider that succeeded for the remaining turns in that review.
5. Stops with a clear error if no configured provider can complete the request.

Quota detection includes HTTP 429 and quota-specific HTTP 402/403 responses. Temporary HTTP 5xx and network/timeout failures also permit provider failover.

Invalid credentials, permission errors unrelated to quota, malformed responses, and invalid requests do not trigger provider switching. This avoids hiding configuration or request defects behind retries.

## Manual provider selection

Set the repository Actions variable `CUDA_REVIEW_PROVIDER` to `openrouter` or `gemini` to pin a provider. A pinned provider does not fail over to the other provider.

Set `CUDA_REVIEW_MODEL` to override the first model for the selected or primary provider. The legacy `OPENROUTER_MODEL` variable remains supported for OpenRouter. Model lists and their order are maintained in `.github/cuda-review.json`.

## Model configuration

Each provider has an ordered `models` list in `.github/cuda-review.json`. Put preferred models first and known compatible alternatives after them. CUDA Review tries the next model after an HTTP 404 response. Quota and availability failures move to the other provider instead of cycling through every model.

The initial defaults are `openrouter/free` and `gemini-3.8-flash`. Model availability, free-tier eligibility, and quotas depend on the provider account and can change. Confirm current availability before relying on a model.

## Reporting and safety

The published advisory review identifies the provider and model that actually responded. Attempts are bounded by the configured provider/model lists and the existing review iteration and token budgets. CUDA Review does not retry invalid requests or silently switch away from a manually pinned provider.

The API keys are read only from Actions secrets. Offline tests mock all provider requests and do not make live API calls. OpenRouter keeps its data-collection policy setting; Gemini uses its direct OpenAI-compatible endpoint.
