import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from lightrag.parser.external.mineru.client import MinerURawClient, official_poll_observer
from lightrag.parser.external.mineru.parser import MinerUParser
from lightrag.parser.external._base import ExternalParserBase
from lightrag_docmind import fallback


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "dummy")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("LIGHTRAG_MINERU_DOCMIND_FALLBACK", "1")
    monkeypatch.setenv("LIGHTRAG_MINERU_QUEUE_FALLBACK_SECONDS", "300")
    monkeypatch.setattr(fallback, "configured", lambda: True)
    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"example")
    source = SimpleNamespace(source_path=pdf, parsed_dir=tmp_path)
    ctx = SimpleNamespace(
        content_data={"parse_engine": "mineru"}, doc_id="doc-test",
        resolve=lambda _: source, source_path=lambda _: pdf, pipeline_cancel_event=None
    )
    now = [0]
    original = fallback.QueueWait
    monkeypatch.setattr(fallback, "QueueWait", lambda seconds, event: original(seconds, event, lambda: now[0]))
    paid = AsyncMock(return_value="docmind")
    monkeypatch.setattr(fallback.DocMindParser, "parse", paid)
    return ctx, source, now, paid


def wire_poll(monkeypatch, now, events):
    steps = iter(events)
    async def primary(self, ctx):
        def request(req):
            now[0], state = next(steps)
            if state == "http-error":
                return httpx.Response(503, text="transient")
            if state is None:
                return httpx.Response(200, json={"code": 0, "data": {}})
            row = {"file_name": "test.pdf", "state": state}
            if state == "done":
                row["full_zip_url"] = "https://example.test/archive.zip"
            return httpx.Response(200, json={"code": 0, "data": {"extract_result": [row]}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(request)) as client:
            return await MinerURawClient()._poll_official_batch(client, "batch", "test.pdf")
    monkeypatch.setattr(ExternalParserBase, "parse", primary)


@pytest.mark.parametrize("events", [
    [(0, "waiting-file"), (400, "pending"), (699, "pending"), (720, "running"), (1500, "done")],
    [(0, "pending"), (500, "running"), (800, "converting"), (1500, "done")],
    [(0, "pending"), (200, None), (400, "pending"), (699, "pending"), (700, "done")],
    [(0, "pending"), (300, "done")],
])
def test_no_charge_for_active_or_completed_jobs(setup, monkeypatch, events):
    ctx, _, now, paid = setup
    wire_poll(monkeypatch, now, events)
    assert asyncio.run(MinerUParser().parse(ctx)).endswith(".zip")
    paid.assert_not_awaited()
    assert official_poll_observer.get() is None


def test_only_confirmed_timeout_switches_once(setup, monkeypatch):
    ctx, _, now, paid = setup
    wire_poll(monkeypatch, now, [(0, "pending"), (299, "pending"), (300, "pending")])
    assert asyncio.run(MinerUParser().parse(ctx)) == "docmind"
    paid.assert_awaited_once_with(ctx)
    assert official_poll_observer.get() is None


@pytest.mark.parametrize("state", ["http-error", "failed"])
def test_errors_are_not_queueing(setup, monkeypatch, state):
    ctx, _, now, paid = setup
    wire_poll(monkeypatch, now, [(0, "pending"), (500, state)])
    with pytest.raises(RuntimeError):
        asyncio.run(MinerUParser().parse(ctx))
    paid.assert_not_awaited()
    assert official_poll_observer.get() is None


def test_resumes_existing_paid_job_without_resubmitting_mineru(setup, monkeypatch):
    ctx, source, _, paid = setup
    journal = source.parsed_dir / ".docmind" / fallback.signature(source.source_path) / "job.json"
    journal.parent.mkdir(parents=True)
    journal.write_text('{"stage":"submitted","job":"existing"}')
    primary = AsyncMock(side_effect=AssertionError("no MinerU resubmission"))
    monkeypatch.setattr(ExternalParserBase, "parse", primary)
    assert asyncio.run(MinerUParser().parse(ctx)) == "docmind"
    paid.assert_awaited_once_with(ctx)


@pytest.mark.parametrize("mode,enabled,page_ranges", [
    ("local", "1", ""), ("official", "0", ""), ("official", "1", "1-3"),
])
def test_disabled_or_ineligible_uses_normal_parser(setup, monkeypatch, mode, enabled, page_ranges):
    ctx, _, _, paid = setup
    monkeypatch.setenv("MINERU_API_MODE", mode)
    monkeypatch.setenv("LIGHTRAG_MINERU_DOCMIND_FALLBACK", enabled)
    monkeypatch.setenv("MINERU_PAGE_RANGES", page_ranges)
    primary = AsyncMock(return_value="default")
    monkeypatch.setattr(ExternalParserBase, "parse", primary)
    assert asyncio.run(MinerUParser().parse(ctx)) == "default"
    paid.assert_not_awaited()


def test_fallback_through_real_sidecar_and_metadata_inputs(setup, monkeypatch):
    import shutil
    from pathlib import Path
    from test_docmind import FIXTURE, fixture

    ctx, source, now, _ = setup
    monkeypatch.undo()
    for k, v in {
        "MINERU_API_MODE": "official", "MINERU_API_TOKEN": "dummy",
        "MINERU_POLL_INTERVAL_SECONDS": "0", "LIGHTRAG_MINERU_DOCMIND_FALLBACK": "true",
        "LIGHTRAG_DOCMIND_ENABLED": "true", "ALIBABA_CLOUD_ACCESS_KEY_ID": "dummy",
        "ALIBABA_CLOUD_ACCESS_KEY_SECRET": "dummy",
    }.items():
        monkeypatch.setenv(k, v)
    if not shutil.which("pdftoppm"):
        pytest.skip("Poppler required")
    shutil.copyfile(FIXTURE / "layout.pdf", source.source_path)
    source.document_name = ctx.file_path = "test.pdf"
    ctx.rag = SimpleNamespace(_persist_parsed_full_docs=AsyncMock())
    ctx.archive_source = AsyncMock()
    queue = fallback.QueueWait
    monkeypatch.setattr(fallback, "QueueWait", lambda seconds, event: queue(seconds, event, lambda: now[0]))
    wire_poll(monkeypatch, now, [(0, "pending"), (301, "pending")])
    rows, sizes = fixture()
    # Use real adapter and sidecar writer; only the paid provider is replayed.
    def replay(path, journal, event):
        assert path == source.source_path
        journal.write_text('{"stage":"submitted","job":"known"}')
        return rows, sizes, None
    monkeypatch.setattr(
        "lightrag_docmind.parser.DocMindClient", lambda: SimpleNamespace(collect=replay)
    )
    result = asyncio.run(MinerUParser().parse(ctx))
    assert result.parse_engine == "docmind"
    assert "Simulated discharge" in result.content
    assert Path(result.blocks_path).is_file()
    ctx.rag._persist_parsed_full_docs.assert_awaited_once()
    ctx.archive_source.assert_awaited_once_with(str(source.source_path))
    assert ctx.rag._persist_parsed_full_docs.await_args.args[1]["parse_engine"] == "docmind"
