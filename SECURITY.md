# Security Policy

## Supported versions

Security fixes target the latest version on the default branch until the project
starts publishing versioned releases.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Use GitHub private
vulnerability reporting when available, or contact the repository owner.

Include:

- affected command or module
- reproduction steps
- expected and actual behavior
- whether credentials, tokens, SSH hosts, model paths, or benchmark artifacts
  are exposed

## Sensitive benchmark data

Do not commit raw hardware profiles or benchmark logs if they expose private
hostnames, IP addresses, usernames, internal registry names, model paths, or
tokens. The repository ignores `outputs/` by default for this reason.
