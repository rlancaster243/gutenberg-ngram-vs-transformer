"""Strip Project Gutenberg boilerplate from plain-text ebooks."""

import re

START_MARKERS = (
    re.compile(r"\*\*\*\s*START OF (?:THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S),
    re.compile(r"\*\*\*\s*START OF THIS PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S),
)
END_MARKERS = (
    re.compile(r"\*\*\*\s*END OF (?:THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S),
    re.compile(r"\*\*\*\s*END OF THIS PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S),
)

# Remove standalone PG header blocks before START when present.
PG_HEADER = re.compile(r"^.*?(?=\*\*\*\s*START OF)", re.S)


def strip_gutenberg_boilerplate(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    for pat in START_MARKERS:
        m = pat.search(text)
        if m:
            text = text[m.end() :]
            break
    for pat in END_MARKERS:
        m = pat.search(text)
        if m:
            text = text[: m.start()]
            break
    text = text.strip()
    # Normalize excessive blank lines while keeping paragraph breaks.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text