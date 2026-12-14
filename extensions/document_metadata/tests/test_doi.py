import pytest

from extensions.document_metadata import doi


pytestmark = pytest.mark.offline


def test_title_page_doi_respects_the_reference_boundary(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.touch()

    def poppler(*args):
        if args[0] == "pdfinfo":
            return b""
        assert args == ("pdftotext", "-f", "1", "-l", "1", "-layout", str(pdf), "-")
        return b"Title\n    https://doi.org/10.1234/article\nReferences\nDOI: 10.1234/cited\n"

    monkeypatch.setattr(doi, "_poppler", poppler)
    assert doi.original_pdf_doi(tmp_path, pdf.name) == doi.DoiEvidence(
        "10.1234/article", "pdf_title_page", "PDF page 1"
    )


@pytest.mark.parametrize(
    "citation",
    [
        b"Digital Object Identifier 10.1234/article     Abstract text",
        b"Accepted manuscript. Citation information: DOI\n10.1234/article, IEEE",
        b"Digital Object Identifier (DOI):\n10.1234/article",
        b"(doi: 10.1234/article)",
        b"Authors 2025. [DOI: 10.1234/article] All rights reserved.",
        b"International Journal of Energy Research https://doi.org/10.1234/article.",
    ],
    ids=["printed-label", "continued-citation", "separate-line", "parentheses", "copyright", "cover-page"],
)
def test_first_page_accepts_publisher_and_repository_doi_formats(tmp_path, monkeypatch, citation):
    pdf = tmp_path / "paper.pdf"
    pdf.touch()
    monkeypatch.setattr(
        doi, "_poppler", lambda command, *args: b"" if command == "pdfinfo" else b"Title\n" + citation,
    )
    assert doi.original_pdf_doi(tmp_path, pdf.name) == doi.DoiEvidence(
        "10.1234/article", "pdf_title_page", "PDF page 1"
    )


@pytest.mark.parametrize(
    "line",
    [
        b"Data Availability https://doi.org/10.1234/dataset",
        b"We build on the method of other authors [DOI: 10.1234/previous].",
        b"Digital Object Identifier 10.1234/one\nDOI: 10.1234/two",
    ],
    ids=["dataset", "in-text-citation", "conflicting-labels"],
)
def test_first_page_leaves_unattributed_or_conflicting_dois_empty(tmp_path, monkeypatch, line):
    pdf = tmp_path / "paper.pdf"
    pdf.touch()
    monkeypatch.setattr(
        doi, "_poppler", lambda command, *args: b"" if command == "pdfinfo" else b"Title\n" + line,
    )
    assert doi.original_pdf_doi(tmp_path, pdf.name) is None


@pytest.mark.parametrize("source_kind", ["ambiguous", "symlink", "relative_escape"])
def test_source_file_lookup_skips_unverified_paths(tmp_path, monkeypatch, source_kind):
    inputs = tmp_path / "inputs"
    archive = inputs / "__parsed__"
    archive.mkdir(parents=True)
    name = "paper.pdf"
    if source_kind == "ambiguous":
        (inputs / name).touch()
        (archive / name).touch()
    else:
        outside = tmp_path / name
        outside.touch()
        if source_kind == "symlink":
            (inputs / name).symlink_to(outside)
        else:
            name = "../paper.pdf"

    calls = []
    monkeypatch.setattr(doi, "_poppler", lambda *args: calls.append(args) or b"")
    assert doi.original_pdf_doi(inputs, name) is None
    assert calls == []
