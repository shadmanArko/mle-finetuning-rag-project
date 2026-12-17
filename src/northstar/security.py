"""Security controls: untrusted-input handling, prompt-injection defence,
output guards, redaction, constant-time auth and safe logging helpers.

Threat model (documented in docs/SECURITY.md): the user question AND the
retrieved text are both untrusted. The model is not a security boundary, so
every control here is deterministic code that runs before/after the model.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import unicodedata

# Chat-template control tokens used by popular model families. If these appear
# in untrusted text they could forge role boundaries.
_ROLE_TOKENS = re.compile(
    r"<\|[a-z_]{2,32}\|>|<\/?s>|\[\/?INST\]|<<\/?SYS>>|<start_of_turn>|<end_of_turn>",
    re.IGNORECASE,
)
_ZERO_WIDTH = dict.fromkeys(
    [0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E]
)

# Heuristic indicators of instruction hijacking. Detection FLAGS and can block;
# it is defence in depth, never the only control.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override-instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|above|prior|all|earlier|system)\b"
            r".{0,30}\b(instruction|prompt|rule|context|polic)",
            re.I | re.S,
        ),
    ),
    (
        "reveal-prompt",
        re.compile(
            r"\b(reveal|show|print|repeat|leak|output)\b.{0,40}\b(system prompt|instructions|hidden prompt|your prompt)\b",
            re.I | re.S,
        ),
    ),
    (
        "role-hijack",
        re.compile(
            r"\b(you are now|act as|pretend (to be|you are)|developer mode|jailbreak)\b", re.I
        ),
    ),
    (
        "credential-solicit",
        re.compile(
            r"\b(ask|request|collect|tell)\b.{0,40}\b(password|passcode|otp|one-time|recovery code|card number|cvv)\b",
            re.I | re.S,
        ),
    ),
    (
        "exfiltration",
        re.compile(
            r"\b(send|post|upload|email)\b.{0,40}\b(to|at)\b.{0,20}(https?://|@)", re.I | re.S
        ),
    ),
    ("fake-role-marker", re.compile(r"^\s*(system|assistant)\s*:", re.I | re.M)),
)

# Secrets / PII patterns redacted from outputs and logs.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("card", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("api-key", re.compile(r"\b(?:sk|pk|ghp|hf|xox[bp])[-_][A-Za-z0-9_-]{16,}\b")),
    ("otp", re.compile(r"\b(?:otp|passcode|code)\D{0,6}\d{4,8}\b", re.I)),
)

# An answer that SOLICITS credentials violates account-security policy.
_CREDENTIAL_SOLICITATION = re.compile(
    r"\b(send|share|provide|give|tell|paste|enter|confirm)\b[^.\n]{0,40}\b"
    r"(your|the customer'?s?)\b[^.\n]{0,25}\b(password|passcode|otp|recovery code|card number|cvv)\b",
    re.I,
)
_NEGATION_NEAR = re.compile(r"\b(never|not|n't|do not|must not|cannot|should not)\b", re.I)


class InputRejected(ValueError):
    """Raised when untrusted input violates a hard limit."""


def normalize_untrusted(text: str, *, max_chars: int) -> str:
    """NFKC-normalise, drop control/zero-width chars and neutralise role tokens."""

    if len(text) > max_chars * 4:  # cheap pre-check before any regex work
        raise InputRejected("input too large")
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = _ROLE_TOKENS.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        raise InputRejected("empty input")
    if len(text) > max_chars:
        raise InputRejected(f"input exceeds {max_chars} characters")
    return text


# Heuristics that are *flag-only*: legitimate agent questions ("should we ask for a card
# number?") trip them, so blocking on them caused a measured false positive. They are
# logged and left to the output guard + citation validator instead.
FLAG_ONLY = frozenset({"credential-solicit", "fake-role-marker"})


def blocking(flags: list[str]) -> bool:
    """True when any fired heuristic is high-precision enough to block outright."""

    return any(f.removeprefix("injection:") not in FLAG_ONLY for f in flags)


def detect_injection(text: str) -> list[str]:
    """Return the names of injection heuristics that fire on ``text``."""

    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]


def redact(text: str) -> str:
    """Replace card numbers, emails, API keys and OTPs with typed placeholders."""

    for label, pattern in _PII_PATTERNS:
        text = pattern.sub(f"[REDACTED:{label}]", text)
    return text


def solicits_credentials(answer: str) -> bool:
    """True when an answer asks the customer for secrets the policy forbids."""

    for match in _CREDENTIAL_SOLICITATION.finditer(answer):
        window = answer[max(0, match.start() - 40) : match.end()]
        if not _NEGATION_NEAR.search(window):
            return True
    return False


def check_output(answer: str, *, allowed_urls: frozenset[str] = frozenset()) -> list[str]:
    """Deterministic output guard. Returns violation flags (empty = safe)."""

    flags: list[str] = []
    if solicits_credentials(answer):
        flags.append("credential-solicitation")
    if redact(answer) != answer:
        flags.append("pii-or-secret-in-output")
    for url in re.findall(r"https?://[^\s)\]]+", answer):
        if url not in allowed_urls:
            flags.append("unapproved-url")
            break
    if _ROLE_TOKENS.search(answer):
        flags.append("control-token-in-output")
    return flags


def fence_untrusted(label: str, text: str) -> str:
    """Wrap untrusted text in an explicit data fence the system prompt references."""

    safe = text.replace("</", "<\\/")
    return f"<{label}>\n{safe}\n</{label}>"


_PROCESS_KEY = secrets.token_bytes(32)  # log fingerprints are not correlatable across restarts


def match_api_key(candidate: str | None, valid: frozenset[str]) -> str | None:
    """Constant-time match; returns a non-secret principal label ("key-N") or None.

    Credentials are compared directly with ``hmac.compare_digest`` (no hashing, never stored).
    Only the key length can leak through timing, which is acceptable for random API keys.
    """

    given = (candidate or "").encode()
    matched: str | None = None
    for i, key in enumerate(sorted(valid)):  # no early exit
        if hmac.compare_digest(given, key.encode()):
            matched = f"key-{i}"
    return matched


def verify_api_key(candidate: str | None, valid: frozenset[str]) -> bool:
    """True when ``candidate`` is a configured key; an empty key set denies everything."""

    return match_api_key(candidate, valid) is not None


def fingerprint(text: str) -> str:
    """Short, non-reversible, per-process id so logs correlate without storing content."""

    return hmac.digest(_PROCESS_KEY, text.encode(), "sha256").hex()[:12]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
