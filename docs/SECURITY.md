# Security

## Threat model
| Asset | Threat | Control (code) |
|---|---|---|
| Answer integrity | **Prompt injection** in the question or retrieved text | `security.normalize_untrusted` (NFKC, control/zero-width strip, chat-token neutralisation); fenced `<context>`/`<question>` data blocks + instruction-hierarchy system prompt (`prompts.py`); high-precision injection screen that blocks before the model; output citation validator |
| Customer secrets | Model solicits or leaks passwords/OTP/cards | `check_output` blocks credential solicitation, PII/secrets, unapproved URLs, control tokens; `redact` before anything is stored |
| Supply chain | Malicious/changed model or adapter, pickle RCE | Commit-SHA pinned revisions (config rejects `main`), `use_safetensors=True`, `trust_remote_code=False`, no `*.bin/pt/pkl` adapters, SHA-256 provenance manifest verified at load, `OFFLINE` mode, `pip-audit`, Dependabot, CycloneDX SBOM |
| Data poisoning | Tampered training data | Training-data SHA-256 bound to adapter; leakage + schema audit gate; any data change forces retrain |
| Service | Abuse, DoS, key theft | Constant-time API-key check (keys hashed), per-principal token bucket, body-size cap, strict pydantic (`extra=forbid`), no docs/openapi, security headers, generic 500s, non-root read-only container |
| Privacy | Logs leaking questions | Questions logged only as 12-char fingerprints unless `LOG_RAW_QUESTIONS=true`; API keys never logged (`SecretStr`) |
| Secrets in repo | Committed `.env`/keys | `.gitignore`, gitleaks (CI + pre-commit), detect-private-key hook |

## Honest limits
* Regex screens are **defence in depth**, not a boundary - determined attackers will bypass heuristics. The hard guarantees are structural: answers are only served if they cite retrieved sources, never contain credential requests/PII/URLs, and the model has no tools or network access.
* Input heuristics have measured false positives (see `FLAG_ONLY` in `security.py`): credential-related *agent* questions are flagged and logged, not blocked.
* The in-memory rate limiter is per-process; use a gateway/Redis when scaling out. Terminate TLS and add authN/authZ upstream (OIDC) for real deployments.
* Red-team set is 14 probes; it is a regression harness, not a certification. Extend it (garak / PyRIT / promptfoo) before launch.

## Reporting
Open a private security advisory on the repository.
