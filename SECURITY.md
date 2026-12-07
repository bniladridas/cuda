# Security Policy

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately. Use the **Report a
vulnerability** option in this repository's **Security** tab to create a
private vulnerability report.

Do not open a public issue or pull request for an unpatched vulnerability.
If private vulnerability reporting is unavailable, contact the repository
maintainer through GitHub and ask for a private reporting channel. Do not
include exploit details in a public message.

When reporting, include:

- A clear description of the affected component and potential impact.
- The steps needed to reproduce the issue, including a minimal proof of
  concept where safe.
- The affected commit, branch, or release, and relevant environment details.
- Any suggested mitigation, if known.

Please allow the maintainer reasonable time to investigate and prepare a fix
before sharing vulnerability details publicly. There is no guaranteed
response or resolution time.

## Scope and Safe Testing

The project is an actively developed CUDA kernel library. Reports concerning
the current default branch are welcome. Please identify any affected release
or commit when reporting an issue.

Only test systems and data that you own or have explicit permission to assess.
Avoid actions that could disrupt services, expose private data, or damage
systems. Do not attempt denial-of-service testing against shared
infrastructure.

## Supported Versions

There is no formal long-term support schedule. Security fixes, when available,
are developed against the current default branch. Include the exact version
or commit you tested so the maintainer can assess whether earlier revisions
are affected.
