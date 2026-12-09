"""Extract readable text from supported Summora input types."""

from __future__ import annotations

import ipaddress
import re
import socket
import zipfile
from html.parser import HTMLParser
from io import BytesIO
from pathlib import PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from xml.etree import ElementTree


MAX_ARTICLE_BYTES = 2 * 1024 * 1024


class _ArticleTextParser(HTMLParser):
    """Collect visible page text while ignoring navigation and scripts."""

    IGNORED_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer"}
    BREAK_TAGS = {"article", "br", "div", "h1", "h2", "h3", "h4", "li", "p", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._ignored_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.IGNORED_TAGS:
            self._ignored_depth += 1
        elif self._ignored_depth == 0 and tag in self.BREAK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.IGNORED_TAGS and self._ignored_depth:
            self._ignored_depth -= 1
        elif self._ignored_depth == 0 and tag in self.BREAK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._ignored_depth == 0:
            self.parts.append(data)


def _xml_text(xml_bytes: bytes) -> str:
    root = ElementTree.fromstring(xml_bytes)
    return " ".join(text.strip() for text in root.itertext() if text and text.strip())


def extract_document_text(uploaded_file) -> str:
    """Extract text from PDF, DOCX, PPTX, TXT, or Markdown uploads."""
    name = uploaded_file.name
    suffix = PurePosixPath(name).suffix.lower()
    data = uploaded_file.getvalue()

    if suffix in {".txt", ".md", ".markdown"}:
        return data.decode("utf-8-sig", errors="replace").strip()

    if suffix == ".pdf":
        try:
            import fitz
        except ImportError as exc:
            raise ValueError("PDF support needs PyMuPDF installed.") from exc

        with fitz.open(stream=data, filetype="pdf") as document:
            return "\n\n".join(page.get_text("text") for page in document).strip()

    if suffix in {".docx", ".pptx"}:
        try:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                if suffix == ".docx":
                    xml = archive.read("word/document.xml")
                    return _xml_text(xml)

                slide_names = sorted(
                    (name for name in archive.namelist()
                     if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
                    key=lambda name: int(re.search(r"slide(\d+)", name).group(1)),
                )
                return "\n\n".join(_xml_text(archive.read(name)) for name in slide_names)
        except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
            raise ValueError("This document could not be read. Please check the file and try again.") from exc

    raise ValueError("Supported documents are PDF, DOCX, PPTX, TXT, and Markdown.")


def _assert_public_host(hostname: str) -> None:
    if not hostname or hostname.lower() in {"localhost", "localhost.localdomain"}:
        raise ValueError("Enter a public article URL.")

    try:
        addresses = {result[4][0] for result in socket.getaddrinfo(hostname, None)}
    except socket.gaierror as exc:
        raise ValueError("The article website could not be reached.") from exc

    if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ValueError("Enter a public article URL.")


def extract_article_text(url: str) -> str:
    """Fetch and extract visible text from a public HTTP(S) article page."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a complete article URL starting with http:// or https://.")

    _assert_public_host(parsed.hostname)
    request = Request(
        url.strip(),
        headers={"User-Agent": "Summora/1.0 (article text extraction)"},
    )

    try:
        with urlopen(request, timeout=12) as response:
            final_host = urlparse(response.geturl()).hostname
            _assert_public_host(final_host)
            content_type = response.headers.get_content_type()
            if not content_type.startswith("text/") and content_type != "application/xhtml+xml":
                raise ValueError("That URL does not point to a readable web page.")
            html = response.read(MAX_ARTICLE_BYTES + 1)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise ValueError("Could not open that article. Check the URL and try again.") from exc

    if len(html) > MAX_ARTICLE_BYTES:
        raise ValueError("That web page is too large to summarize.")

    parser = _ArticleTextParser()
    parser.feed(html.decode("utf-8", errors="replace"))
    return re.sub(r"[ \t]+", " ", "\n".join(parser.parts)).strip()
