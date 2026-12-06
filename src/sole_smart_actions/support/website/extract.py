"""Text extraction and normalisation for monitored pages (HTML and PDF), without new dependencies.

* HTML: the standard-library parser keeps the main text and drops scripts, styles, navigation, headers, footers,
  sidebars, forms, cookie banners and other boilerplate (by tag and by class / id hints). Links are collected for
  discovery.
* PDF: ``pypdf`` is used if it is installed (optional); otherwise a minimal built-in reader extracts text drawn with
  simple string operators (uncompressed or Flate-compressed content streams). PDFs with embedded font encodings may
  need ``pypdf`` (documented limitation).
* Normalisation removes cosmetic differences (whitespace, case of bullet characters, repeated lines, dates such as
  "Last updated ...", copyright lines) so the content hash changes only for meaningful edits.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from html.parser import HTMLParser
from urllib.parse import urljoin

SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg", "iframe", "button",
             "select", "template", "head"}
BLOCK_TAGS = {"p", "div", "section", "article", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "br", "tr",
              "td", "th", "dt", "dd", "summary", "details", "main", "table", "blockquote"}
BOILERPLATE_HINT = re.compile(r"(^|[-_ ])(nav|navbar|menu|footer|header|cookie|sidebar|breadcrumb|social|share|popup|"
                              r"banner|newsletter|subscribe|skip-link|site-title|widget)([-_ ]|$)", re.I)
VOID = {"br", "img", "hr", "meta", "link", "input", "source", "wbr", "area", "base", "col", "embed", "param", "track"}
NOISE_LINE = re.compile(r"^(©|copyright\b|all rights reserved|last (updated|modified)|posted on|share this|"
                        r"skip to content|read more|cookie|accept|toggle navigation|menu)\b", re.I)


class _Text(HTMLParser):
    def __init__(self, base_url: str = ""):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.parts: list[str] = []
        self.links: list[str] = []
        self.title = ""
        self._skip: list[str] = []          # stack of open tags being skipped
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("href") and not self._skip:
            self.links.append(urljoin(self.base_url, a["href"]))
        if tag == "title":
            self._in_title = True
        if self._skip:
            if tag not in VOID:
                self._skip.append(tag)
            return
        hint = f"{a.get('class', '')} {a.get('id', '')} {a.get('role', '')}"
        container = tag in ("html", "body", "main", "article")      # themes put layout classes on <body>
        if tag in SKIP_TAGS or (tag not in VOID and not container and BOILERPLATE_HINT.search(hint)) or \
                a.get("aria-hidden") == "true":
            if tag not in VOID:
                self._skip.append(tag)
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if self._skip:
            if tag in self._skip:
                while self._skip and self._skip.pop() != tag:
                    pass
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str, base_url: str = "") -> tuple[str, list[str], str]:
    """(normalised main text, absolute links, title)."""
    p = _Text(base_url)
    try:
        p.feed(html)
        p.close()
    except Exception:                       # malformed HTML: keep what was parsed
        pass
    return normalize("".join(p.parts)), p.links, " ".join(p.title.split())


# ------------------------------------------------------------------ PDF
_STR = re.compile(rb"\((?:\\.|[^\\)])*\)")
_OPS = re.compile(rb"(\((?:\\.|[^\\)])*\)\s*(?:Tj|'|\"))|(\[(?:[^\]\\]|\\.)*\]\s*TJ)|(T\*|Td|TD|ET)")


def _pdf_string(raw: bytes) -> str:
    s = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(s):
        c = s[i]
        if c == 0x5C and i + 1 < len(s):                   # backslash escape
            n = s[i + 1]
            mapping = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12, ord("("): 40, ord(")"): 41,
                       0x5C: 0x5C}
            if n in mapping:
                out.append(mapping[n])
                i += 2
                continue
            if 48 <= n <= 55:                              # octal
                j = i + 1
                digits = b""
                while j < len(s) and len(digits) < 3 and 48 <= s[j] <= 55:
                    digits += bytes([s[j]])
                    j += 1
                out.append(int(digits, 8) & 0xFF)
                i = j
                continue
            i += 2
            continue
        out.append(c)
        i += 1
    return out.decode("latin-1")


def _content_text(content: bytes) -> str:
    lines, cur = [], []
    for m in _OPS.finditer(content):
        if m.group(1):
            cur.append(_pdf_string(_STR.search(m.group(1)).group(0)))
        elif m.group(2):
            cur.append("".join(_pdf_string(x) for x in _STR.findall(m.group(2))))
        else:
            if cur:
                lines.append("".join(cur))
                cur = []
    if cur:
        lines.append("".join(cur))
    return "\n".join(lines)


def pdf_to_text(data: bytes) -> tuple[str, str]:
    """(normalised text, method)."""
    try:
        import io

        import pypdf  # optional dependency
        reader = pypdf.PdfReader(io.BytesIO(data))
        return normalize("\n".join((page.extract_text() or "") for page in reader.pages)), "pypdf"
    except ImportError:
        pass
    except Exception:
        pass
    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", data, re.S):
        raw = m.group(1)
        head = data[max(0, m.start() - 400):m.start()]
        if b"/FlateDecode" in head:
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                continue
        if b"Tj" in raw or b"TJ" in raw:
            chunks.append(_content_text(raw))
    return normalize("\n".join(chunks)), "builtin"


# ------------------------------------------------------------------ normalisation, hashing, Q&A pairs
def normalize(text: str) -> str:
    out, seen = [], set()
    for line in (text or "").replace("\r", "\n").split("\n"):
        line = " ".join(line.replace(" ", " ").split()).strip(" •·-–*")
        if len(line) < 3 or NOISE_LINE.match(line):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return "\n".join(out)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.lower().encode("utf-8")).hexdigest()


QUESTION = re.compile(r"^(?:q[:.)]\s*|\d+[.)]\s*)?(.{8,200}\?)\s*$", re.I)


def qa_pairs(text: str, limit: int = 20) -> list[dict]:
    """Question lines (ending with '?') and the text up to the next question."""
    pairs, q, ans = [], None, []
    for line in text.split("\n"):
        m = QUESTION.match(line)
        if m:
            if q and ans:
                pairs.append({"question": q, "answer": " ".join(ans)[:1500]})
            q, ans = m.group(1).strip(), []
        elif q:
            ans.append(re.sub(r"^(a[:.)]\s*)", "", line, flags=re.I))
    if q and ans:
        pairs.append({"question": q, "answer": " ".join(ans)[:1500]})
    return pairs[:limit]
