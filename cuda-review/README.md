# CUDA Review providers

CUDA Review uses one explicitly selected model provider per run.

## Default: OpenRouter

The default remains OpenRouter. Keep the repository secret `OPENROUTER_API_KEY` configured. The optional repository variable `CUDA_REVIEW_MODEL` overrides the configured model.

## Optional: Gemini Developer API

To use Google's Gemini Developer API directly:

1. Create an API key in [Google AI Studio](https://aistudio.google.com/).
2. Add it to the repository Actions secrets as `GEMINI_API_KEY`.
3. Set the repository Actions variable `CUDA_REVIEW_PROVIDER` to `gemini`.
4. Optionally set `CUDA_REVIEW_MODEL` to a model available to the API key.

When the provider variable is unset, CUDA Review continues to use OpenRouter. The configured Gemini default is `gemini-3.8-flash`.

The Gemini Developer API offers free input and output tokens for eligible models, but availability and request limits vary by model and project. Free-tier content may be used by Google to improve its products. Check the [current pricing and tier details](https://ai.google.dev/gemini-api/docs/pricing) before enabling it.

The API key is read only from the Actions secret and is never stored in repository files. CI tests mock provider requests and do not make live API calls.

Provider selection is explicit. This implementation does not automatically fail over between providers, so each review report identifies the model that actually responded.
