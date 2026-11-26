"""Build figure-context documents: caption + text inside the figure + sentences that reference it."""

import re

from app.ingest.types import ParsedElement

MAX_INNER_CHARS = 1500
MAX_REFERENCES = 3
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _reference_pattern(label: str) -> re.Pattern:
    kind, number = label.split(" ", 1)
    prefix = r"(?:Figure|Fig\.?|Chart|Graph|Exhibit)" if kind == "Figure" else r"Table"
    return re.compile(rf"\b{prefix}\s*{re.escape(number)}(?![\d.]\d)", re.I)


def add_figure_context(elements: list[ParsedElement]) -> None:
    """Rewrite each figure element's text in place into a self-contained, retrievable description."""
    body = [e for e in elements if e.element_type == "text"]
    for fig in (e for e in elements if e.element_type == "figure"):
        label, caption = fig.meta.get("label"), fig.meta.get("caption")
        inner = (fig.meta.get("inner_text") or "")[:MAX_INNER_CHARS]
        references: list[str] = []
        if label:
            pattern = _reference_pattern(label)
            for el in body:
                for sentence in SENTENCE_SPLIT.split(el.text):
                    if pattern.search(sentence) and sentence not in references:
                        references.append(sentence.strip())
                if len(references) >= MAX_REFERENCES:
                    break
        fig.meta["references"] = references
        header = f"[{label}] " if label else f"[Figure on page {fig.page}] "
        parts = [header + (caption or "(no caption)")]
        if inner:
            parts.append(f"Text inside figure: {inner}")
        if references:
            parts.append("Referenced in text: " + " ".join(references))
        fig.text = "\n".join(parts)
