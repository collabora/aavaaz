"""
PII (Personally Identifiable Information) redaction for transcription output.

Uses regex patterns to detect and redact common PII types:
- Social Security Numbers (SSN)
- Credit/debit card numbers
- Phone numbers (US formats)
- Email addresses
- IP addresses

All redaction is applied as a post-processing step on transcription text.
"""

import re

# Redaction placeholder per PII type
_REDACTION_MAP = {
    "ssn": "[SSN_REDACTED]",
    "credit_card": "[CARD_REDACTED]",
    "phone": "[PHONE_REDACTED]",
    "email": "[EMAIL_REDACTED]",
    "ip_address": "[IP_REDACTED]",
}

_EMAIL_LOCAL_PART = r"[a-z0-9_%+-]+(?:(?:\.|\s+dot\s+)[a-z0-9_%+-]+)*"
_EMAIL_DOMAIN_LABEL = r"[a-z0-9-]+"
_EMAIL_DOMAIN_DOT = r"(?:\.|\s+dot\s+)"
_EMAIL_PATTERN = re.compile(
    rf"\b{_EMAIL_LOCAL_PART}(?:@|\s+at\s+){_EMAIL_DOMAIN_LABEL}"
    rf"(?:{_EMAIL_DOMAIN_DOT}{_EMAIL_DOMAIN_LABEL})*"
    rf"{_EMAIL_DOMAIN_DOT}[a-z]{{2,}}\b",
    re.IGNORECASE,
)

_NOT_AFTER_DIGIT = r"(?<!\d)(?<!\d[-.\s])"
_NOT_BEFORE_DIGIT = r"(?![-.\s]?\d)"


def _digits(count: int, separators: str) -> str:
    # whisper writes digits read out one at a time as "5-5-5-1-2-3-4-5-6-7"
    return rf"\d(?:[{separators}]?\d){{{count - 1}}}"


# Regex patterns for PII detection
_PATTERNS = {
    "ssn": re.compile(_NOT_AFTER_DIGIT + _digits(9, r"-\s") + _NOT_BEFORE_DIGIT),
    "credit_card": re.compile(_NOT_AFTER_DIGIT + _digits(16, r"-\s") + _NOT_BEFORE_DIGIT),
    "phone": re.compile(
        _NOT_AFTER_DIGIT
        + r"(?:\+?1[-.\s]?)?"
        + rf"(?:\(\d{{3}}\)\s?\d{{3}}[-.\s]?\d{{4}}|{_digits(10, r'-.\s')}|{_digits(7, r'-.\s')})"
        + _NOT_BEFORE_DIGIT
    ),
    "email": _EMAIL_PATTERN,
    "ip_address": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
    ),
}

ALL_PII_TYPES = set(_PATTERNS.keys())

# Apply in this order: longer/more-specific patterns first
_APPLICATION_ORDER = ["credit_card", "ssn", "ip_address", "email", "phone"]


def redact_pii(
    text: str,
    pii_types: set[str] | None = None,
    custom_patterns: dict | None = None,
) -> str:
    """Redact PII from text using regex patterns.

    Args:
        text: Input text to redact.
        pii_types: Set of PII types to redact. If None, redacts all types.
            Valid types: "ssn", "credit_card", "phone", "email", "ip_address".
        custom_patterns: Optional dict mapping label -> (compiled regex, replacement string).

    Returns:
        Text with PII replaced by redaction placeholders.
    """
    if not text:
        return text

    types_to_check = pii_types if pii_types is not None else ALL_PII_TYPES

    # Apply in fixed order: longer patterns first to prevent partial matches
    for pii_type in _APPLICATION_ORDER:
        if pii_type in types_to_check and pii_type in _PATTERNS:
            text = _PATTERNS[pii_type].sub(_REDACTION_MAP[pii_type], text)

    if custom_patterns:
        for label, (pattern, replacement) in custom_patterns.items():
            text = pattern.sub(replacement, text)

    return text


def redact_segment(
    segment: dict,
    pii_types: set[str] | None = None,
    custom_patterns: dict | None = None,
) -> dict:
    text = redact_pii(segment["text"], pii_types=pii_types, custom_patterns=custom_patterns)
    if text == segment["text"]:
        return segment
    segment["text"] = text
    # words hold the unredacted text, and one match can span several of them
    segment.pop("words", None)
    return segment


def get_supported_pii_types() -> list[str]:
    """Return list of supported PII type names."""
    return sorted(ALL_PII_TYPES)
