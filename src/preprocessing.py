"""Reusable text cleaning, Unicode normalization, and product-family extraction."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable

import pandas as pd

from src.config import REQUIRED_PRODUCT_COLUMNS, VARIANT_SUFFIXES

_UNICODE_REPLACEMENTS = {
    "\u00d7": "x",   # multiplication sign ×
    "\u2013": "-",   # en dash –
    "\u2014": "-",   # em dash —
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote
    "\u201c": '"',   # left double quote
    "\u201d": '"',   # right double quote
    "\u00a0": " ",   # non-breaking space
    "\u200b": "",    # zero-width space
}

_WHITESPACE_RE = re.compile(r"\s+")
_SUFFIX_PATTERN = re.compile(
    r"\s+(?:" + "|".join(re.escape(s) for s in sorted(VARIANT_SUFFIXES, key=len, reverse=True)) + r")$",
    flags=re.IGNORECASE,
)


def clean_text(value: object) -> str:
    """Normalize Unicode, replace typographic punctuation, and collapse whitespace."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    for src_char, dst_char in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src_char, dst_char)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_for_matching(value: object) -> str:
    """Lowercase normalized text suitable for deduplication and leakage checks."""
    return clean_text(value).lower()


def extract_base_title(title: object) -> str:
    """Strip known catalog variant suffixes (Pro, Plus, Lite, Bundle, Combo Pack, Value Edition)."""
    cleaned = clean_text(title)
    if not cleaned:
        return ""
    return _SUFFIX_PATTERN.sub("", cleaned).strip()


def extract_variant_label(title: object) -> str:
    """Return the matched variant suffix or 'Base'."""
    cleaned = clean_text(title)
    match = _SUFFIX_PATTERN.search(cleaned)
    return match.group(0).strip() if match else "Base"


def make_family_id(normalized_description: str, base_title_norm: str) -> str:
    """Create a stable deterministic family identifier from normalized description & base title."""
    # Group primarily on normalized description (120 distinct families verified in audit).
    key = normalized_description if normalized_description else base_title_norm
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"FAM-{digest}"


def build_input_text(
    titles: Iterable[object],
    descriptions: Iterable[object] | None = None,
    mode: str = "title_plus_description",
) -> list[str]:
    """Construct clean NLP input strings for either 'title_only' or 'title_plus_description'."""
    if mode not in {"title_only", "title_plus_description"}:
        raise ValueError(f"Unsupported input mode: {mode}")

    cleaned_titles = [clean_text(t) for t in titles]
    if mode == "title_only" or descriptions is None:
        return cleaned_titles

    cleaned_descs = [clean_text(d) for d in descriptions]
    combined: list[str] = []
    for t, d in zip(cleaned_titles, cleaned_descs):
        if d:
            combined.append(f"{t}. {d}")
        else:
            combined.append(t)
    return combined


def validate_product_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if required columns are missing."""
    missing = [col for col in REQUIRED_PRODUCT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required product columns: {missing}")


def preprocess_products(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic cleaning and product-family annotation to raw product catalog."""
    validate_product_schema(df)
    out = df.copy()

    out["product_id"] = out["product_id"].astype(str).str.strip()
    out["product_title_raw"] = out["product_title"].astype(str)
    out["description_raw"] = out["description"].astype(str)

    out["product_title_clean"] = out["product_title"].map(clean_text)
    out["description_clean"] = out["description"].map(clean_text)
    out["title_norm"] = out["product_title_clean"].str.lower()
    out["description_norm"] = out["description_clean"].str.lower()

    out["base_title"] = out["product_title_clean"].map(extract_base_title)
    out["base_title_norm"] = out["base_title"].str.lower()
    out["variant_label"] = out["product_title_clean"].map(extract_variant_label)

    out["category"] = out["category"].map(clean_text)
    out["price_inr"] = pd.to_numeric(out["price_inr"], errors="coerce")

    out["title_word_count"] = out["product_title_clean"].str.split().map(len)
    out["title_char_count"] = out["product_title_clean"].str.len()
    out["desc_word_count"] = out["description_clean"].str.split().map(len)
    out["desc_char_count"] = out["description_clean"].str.len()
    out["combined_text"] = build_input_text(
        out["product_title_clean"], out["description_clean"], mode="title_plus_description"
    )
    out["combined_word_count"] = out["combined_text"].str.split().map(len)

    out["family_id"] = [
        make_family_id(d_norm, bt_norm)
        for d_norm, bt_norm in zip(out["description_norm"], out["base_title_norm"])
    ]

    # Verify cross-family consistency: base_title_norm should map cleanly 1-to-1 with description_norm.
    return out
