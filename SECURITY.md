# Security policy

## Supported versions

Security fixes go into the latest release. Please update before reporting a problem.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub: open the
[Security tab](https://github.com/devwhodevs/engraph/security/advisories/new) of this
repository and choose **Report a vulnerability**. Include the version, the steps to
reproduce, and what an attacker could do.

You will get a reply once the report has been reviewed, and credit in the release notes
if you want it.

## Security model

engraph gives AI agents access to one vault. Agents read untrusted text, so treat every
tool call as if someone else may have written it.

- Tools can read, change, and delete notes inside the vault. Use `--read-only` if an agent
  should not change notes.
- Tools must not reach files outside the vault. A way around this is a vulnerability.
- Anyone with a write key for the HTTP API can change notes in the vault.
