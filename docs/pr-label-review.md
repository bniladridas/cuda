# PR metadata review

The PR reviewer extends the existing Label Review system without changing the
issue-review path. It reads the live PR title, body, changed files and diff,
then asks the explicitly configured OpenRouter model (openrouter/free) to
recommend existing repository labels and one open milestone, or abstain.

## Enablement

1. Add the repository secret OPENROUTER_API_KEY.
2. Add repository variable PR_LABEL_REVIEW_ENABLED=true to enable proposals.
3. Add a protected GitHub Environment named pr-label-review and configure
   required reviewers.
4. Only when ready to allow approved writes, set
   PR_LABEL_REVIEW_APPLY=true. The apply job pauses at the protected
   Environment before it receives issues: write.

The provider and model are explicit in label-review/engine/pr_review.py.
There is no alternate provider or paid-model fallback. If the secret is
missing or the provider fails, the proposal job fails closed. OpenRouter HTTP
failures are reported by status code in the workflow log. Connection failures
are reported separately with the connection reason. Neither response bodies
nor request credentials are logged. The HTTP status can distinguish responses
such as provider rejection and rate limiting; connection diagnostics identify
transport failures.

## Trust boundaries

- The workflow uses pull_request_target so it runs the base-branch workflow.
  It never checks out or executes code from the pull request.
- Proposal generation has read-only pull-requests and issues permissions.
  Commenting is a separate job. Metadata writes are a separate Environment-
  protected job with only issues: write.
- The model can select only labels returned by the live repository labels API
  and milestones returned by the live open-milestones API.
- Evidence must name a changed file and quote text present in the actual diff.
  Empty, oversized, unavailable or malformed diffs fail closed.
- The proposal job uploads a short-lived artifact containing the proposal
  and its comment. The comment job downloads it, verifies it against the live
  PR, and rebuilds it only if the original proposal is stale. It then uploads
  the verified proposal for the protected apply job. The apply job checks the
  artifact digest and fetches the PR again, verifying its title, body,
  base/head SHAs, file list, full diff, labels and milestone before writing.
- Applying only adds labels and optionally sets a milestone. Existing labels
  are preserved. The reviewer never removes labels, closes or merges a PR,
  assigns people, changes branches or publishes releases.

The proposal job is gated by PR_LABEL_REVIEW_ENABLED=true. When it is unset
or false, the proposal, comment and apply jobs are all skipped, including for
manual dispatch. PR_LABEL_REVIEW_APPLY=true controls only the final protected
write job. Existing issue review continues through label-review.yml unchanged.

## Local tests

Run the existing engine tests and the PR-specific tests with:

    python3 -m unittest discover -s label-review/tests

No CUDA toolkit or GPU is required. These tests do not claim GPU runtime
validation.
