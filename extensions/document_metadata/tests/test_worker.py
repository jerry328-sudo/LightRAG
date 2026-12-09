import json
from unittest.mock import AsyncMock

import pytest

from extensions.document_metadata import worker


pytestmark = pytest.mark.offline


def test_parsed_text_preserves_body_and_only_adds_successful_workspace_analysis(
    tmp_path,
):
    inputs = tmp_path / "inputs"
    directory = inputs / "__parsed__" / "report.parsed"
    directory.mkdir(parents=True)
    (directory / "report.blocks.jsonl").touch()
    (directory / "report.tables.json").write_text(
        json.dumps(
            {
                "tables": {
                    "table-a": {
                        "heading": "Results",
                        "llm_analyze_result": {
                            "status": "success",
                            "description": "Retained analysis",
                        },
                    },
                    "table-b": {
                        "llm_analyze_result": {
                            "status": "error",
                            "description": "Unusable analysis",
                        }
                    },
                }
            }
        )
    )
    body = "Full beginning.\n\nFull end."
    doc = {
        "content": "{{LRdoc}}" + body,
        "parse_format": "lightrag",
        "sidecar_location": directory.as_uri(),
    }

    result = worker.parsed_text(doc, inputs)

    assert result.startswith(body)
    assert "Retained analysis" in result
    assert "Unusable analysis" not in result
    assert worker.parsed_text(doc, inputs / "otherworkspace") == body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "previous_attempts, expected_status", [(0, "pending"), (2, "failed")]
)
async def test_failed_extraction_records_distinct_retry_status(
    monkeypatch, tmp_path, previous_attempts, expected_status
):
    save = AsyncMock()
    complete = AsyncMock(side_effect=RuntimeError("raw provider error"))
    monkeypatch.setattr(worker.store, "finish_document", save)
    doc = {
        "id": "doc-88",
        "content": "parsed text",
        "parse_format": "raw",
        "sidecar_location": None,
        "attempts": previous_attempts,
    }

    await worker.handle_document(None, "workspace", doc, tmp_path, complete, "model")

    complete.assert_awaited_once()
    save.assert_awaited_once()
    _db, workspace, saved_doc, metadata, job = save.await_args.args
    assert workspace == "workspace"
    assert saved_doc == doc
    assert metadata is None
    assert job["status"] == expected_status
    assert job["attempts"] == previous_attempts + 1
    assert job["error"] == "RuntimeError"
    assert ("after" in job) is (expected_status == "pending")


@pytest.mark.asyncio
async def test_output_budget_errors_record_the_stage_without_model_output(monkeypatch, tmp_path):
    save = AsyncMock()
    complete = AsyncMock(return_value=json.dumps({"summary": "private response text " * 1300}))
    monkeypatch.setattr(worker.store, "finish_document", save)
    document = {
        "id": "doc-oversized",
        "content": "parsed text",
        "parse_format": "raw",
        "sidecar_location": None,
        "attempts": 2,
    }

    await worker.handle_document(None, "workspace", document, tmp_path, complete, "model")

    assert complete.await_count == 2
    _, _, _, metadata, job = save.await_args.args
    assert metadata is None and job["status"] == "failed"
    assert job["error_detail"].startswith("full: metadata response exceeds the output budget (")
    assert "private response text" not in job["error_detail"]


@pytest.mark.asyncio
async def test_metadata_worker_persists_pdf_article_doi_when_ocr_omits_it(monkeypatch, tmp_path):
    from extensions.document_metadata import doi

    archive = tmp_path / "__parsed__"
    archive.mkdir()
    original = archive / "paper-with-parser-hint.pdf"
    original.touch()

    def pdfinfo(*args):
        assert args == ("pdfinfo", "-meta", str(original))
        return b'''<metadata xmlns:pdfx="http://ns.adobe.com/pdfx/1.3/">
            <pdfx:WPS-ARTICLEDOI>10.1234/Original</pdfx:WPS-ARTICLEDOI>
            <pdfx:WPS-JOURNALDOI>10.1234/journal</pdfx:WPS-JOURNALDOI>
        </metadata>'''

    monkeypatch.setattr(doi, "_poppler", pdfinfo)
    persist = AsyncMock()
    monkeypatch.setattr(worker.store, "finish_document", persist)
    document = {
        "id": "doc-publisher",
        "file_path": "paper.pdf",
        "source_file": original.name,
        "content": "# Article\nThe OCR rendered the identifier 10.1234_Original.",
        "parse_format": "raw",
        "sidecar_location": None,
        "attempts": 0,
    }

    await worker.handle_document(
        None, "default", document, tmp_path, AsyncMock(return_value='{}'), "model"
    )

    _, _, _, saved, job = persist.await_args.args
    assert job == {"status": "done"}
    assert saved["identifiers"] == [{"type": "doi", "value": "10.1234/original"}]
    assert saved["field_sources"]["identifiers"]["doi"]["kind"] == "pdf_metadata"
