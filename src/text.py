"""Shared text normalization for Albanian-English lexical data."""

import unicodedata


def normalize_token(token: str) -> str:
    """Normalize a single dictionary or vocabulary token.

    NFC preserves Albanian letters such as ``ë`` and ``ç`` in a canonical form.
    Case folding makes dictionary lookups consistent across both languages.
    """
    return unicodedata.normalize("NFC", token.strip()).casefold()
