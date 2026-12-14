"""Read article DOI evidence from a PDF independently of its parsed body."""

import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from xml.etree import ElementTree


_DOI = r"10\.[0-9]{4,9}/[-a-z0-9._;()/:<>]{1,292}"
_DOI_URL = r"https?://(?:dx\.)?doi\.org/"
_DOI_PREFIX = rf"(?:doi[ \t]*:[ \t]*|{_DOI_URL})"
_STANDALONE_DOI = re.compile(rf"(?im)^[ \t]*{_DOI_PREFIX}({_DOI})[ \t\r]*$")
_FIRST_PAGE_LABEL = (
    r"(?:digital[ \t]+object[ \t]+identifier(?:[ \t]+\(doi\))?"
    r"|doi(?:[ \t]+\(link to publication from publisher\))?)"
)
_LABELED_FIRST_PAGE_DOI = re.compile(
    rf"(?im)(?:^[ \t]*(?:[\[(][ \t]*)?|\bcitation information[ \t]*:[ \t]*"
    rf"|^[ \t]*published online[^\n]{{0,150}}?[ \t])"
    rf"{_FIRST_PAGE_LABEL}[ \t]*:?[ \t]*(?:\r?\n[ \t]*)?"
    rf"(?:{_DOI_URL})?({_DOI})(?=[ \t\r\n,;\])]|$)"
)
_RIGHTS_DOI = re.compile(rf"(?i)\[doi[ \t]*:[ \t]*({_DOI})\][ \t]+all rights reserved\b")
_EARLY_CITATION_URL = re.compile(
    rf"(?i)^(publication\.|[A-Z][A-Z0-9&',. -]{{1,100}}?)[ \t]+{_DOI_URL}({_DOI})[ \t]*$"
)
_PUBLICATION_WORD = re.compile(
    r"(?i)\b(?:publication|journal|letters|transactions|proceedings|reviews?|storage|conference|vol)\b"
)
_RELATED_RESOURCE_WORD = re.compile(r"(?i)\b(?:data(?:set)?|code|supplementary|related|references?)\b")
_EARLY_CITATION_LINES = 8
_BODY_HEADING = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\d+\.?[ \t]+)?(?:abstract|introduction|references|bibliography)\b"
)
_MAX_PDF_OUTPUT = 512 * 1024
_XMP_TAGS = {
    "{http://purl.org/dc/elements/1.1/}identifier",
    "{http://crossref.org/crossmark/1.0/}DOI",
    "{http://ns.adobe.com/pdfx/1.3/}doi",
    "{http://ns.adobe.com/pdfx/1.3/}WPS-ARTICLEDOI",
}


@dataclass(frozen=True)
class DoiEvidence:
    value: str
    kind: str
    locator: str


def _canonical_doi(value: str) -> str | None:
    value = unicodedata.normalize("NFKC", value).strip().lower()
    value = re.sub(rf"^{_DOI_PREFIX}", "", value)
    return value if len(value) <= 300 and re.fullmatch(_DOI, value) else None


def _doi_lines(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", text)
    return {
        canonical
        for match in _STANDALONE_DOI.finditer(text)
        if (canonical := _canonical_doi(match[1].rstrip("."))) is not None
    }


def _first_page_dois(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", text)
    candidates = _doi_lines(text)
    for match in chain(_LABELED_FIRST_PAGE_DOI.finditer(text), _RIGHTS_DOI.finditer(text)):
        value = match[1].rstrip(".")
        while value.endswith(")") and value.count(")") > value.count("("):
            value = value[:-1].rstrip(".")
        if canonical := _canonical_doi(value):
            candidates.add(canonical)
    if candidates:
        return candidates

    # Some repository cover pages put the citation's DOI after the journal
    # name. Limit unlabelled URL matches to the leading bibliographic lines.
    header = islice((line.strip() for line in text.splitlines() if line.strip()), _EARLY_CITATION_LINES)
    return {
        canonical
        for line in header
        if (match := _EARLY_CITATION_URL.fullmatch(line))
        and _PUBLICATION_WORD.search(match[1])
        and not _RELATED_RESOURCE_WORD.search(match[1])
        and (canonical := _canonical_doi(match[2].rstrip(".")))
    }


def parsed_title_doi(text: str) -> DoiEvidence | None:
    """Only accept an explicit DOI line before the parsed document body."""
    header = _BODY_HEADING.split(text[:6000], maxsplit=1)[0]
    candidates = _doi_lines(header)
    if len(candidates) == 1:
        return DoiEvidence(candidates.pop(), "parsed_title_page", "Document front matter")
    return None


def _xmp_dois(xml: bytes) -> set[str]:
    if not xml or b"\x00" in xml or b"<!DOCTYPE" in xml.upper():
        return set()
    try:
        root = ElementTree.fromstring(xml)
    except (ElementTree.ParseError, LookupError, ValueError):
        return set()

    def is_doi_field(tag):
        return tag in _XMP_TAGS or (
            tag.startswith("{http://prismstandard.org/namespaces/basic/")
            and tag.endswith("}doi")
        )

    values = []
    for element in root.iter():
        if is_doi_field(element.tag) and element.text:
            values.append(element.text)
        values.extend(value for tag, value in element.attrib.items() if is_doi_field(tag))
    return {doi for value in values if (doi := _canonical_doi(value))}


def _pdf_source(input_dir: Path, source_file: str | None) -> Path | None:
    if not source_file or "\\" in source_file or Path(source_file).name != source_file:
        return None
    if Path(source_file).suffix.casefold() != ".pdf":
        return None
    candidates = []
    for root in (input_dir, input_dir / "__parsed__"):
        path = root / source_file
        try:
            if path.resolve(strict=True) == path and path.is_file():
                candidates.append(path)
        except (OSError, RuntimeError, ValueError):
            continue
    return candidates[0] if len(candidates) == 1 else None


def _poppler(*args: str) -> bytes:
    """Limit untrusted PDF processing to a small subprocess output and runtime."""
    try:
        with tempfile.TemporaryFile() as output:
            result = subprocess.run(
                [
                    "prlimit", "--as=536870912", "--cpu=6", "--core=0",
                    f"--fsize={_MAX_PDF_OUTPUT}", "--", *args,
                ],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=False,
            )
            if result.returncode == 0:
                output.seek(0)
                return output.read(_MAX_PDF_OUTPUT)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return b""


def original_pdf_doi(input_dir: Path, source_file: str | None) -> DoiEvidence | None:
    path = _pdf_source(input_dir, source_file)
    if path is None:
        return None
    embedded = _xmp_dois(_poppler("pdfinfo", "-meta", str(path)))
    if len(embedded) == 1:
        return DoiEvidence(embedded.pop(), "pdf_metadata", "PDF XMP article identifier")
    if embedded:
        return None
    page = _poppler("pdftotext", "-f", "1", "-l", "1", "-layout", str(path), "-")
    # A short document may already start its references on the first page.
    before_references = re.split(
        r"(?im)^[ \t]*(?:[0-9]+\.?[ \t]+)?(?:references|bibliography)\b",
        page.decode("utf-8", errors="replace").replace("\f", "\n"),
        maxsplit=1,
    )[0]
    visible = _first_page_dois(before_references)
    if len(visible) == 1:
        return DoiEvidence(visible.pop(), "pdf_title_page", "PDF page 1")
    return None
