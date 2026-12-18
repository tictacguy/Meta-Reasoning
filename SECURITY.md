# Security policy

## Supported versions

Meta-Reasoning is in early development (0.x). Security fixes go into the latest release only.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through
GitHub: open the repository's **Security** tab and choose **Report a vulnerability**.

Include what you found, how to reproduce it and which version you used. The maintainer
will acknowledge the report, work on a fix and, once it is released, may publish a
security advisory, crediting the reporter if they wish.

## Scope

Meta-Reasoning sends prompts to the language model backend you configure and parses
what comes back. Treat model output as untrusted input in your own application. Do not
put credentials in prompts, tasks or ledgers you save to disk.
