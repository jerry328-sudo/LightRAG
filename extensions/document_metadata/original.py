"""Read a verified archived PDF from the active workspace only."""
import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, HTTPException, Path as PathParameter
from fastapi.responses import Response

from lightrag.api.routers.document_routes import _archived_file_readings
from lightrag.utils_pipeline import resolve_sidecar_uri

from .images import _open_artifact

MAX_BYTES = 12 * 1024 * 1024
DOC_ID = r"^doc-[0-9a-f]{32}$"


def load_original(root, document_id, filename, uri):
    if not isinstance(filename, str) or Path(filename).name != filename or '\\' in filename:
        raise HTTPException(404, "No unambiguous original source")
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(415, "Original retrieval currently supports PDF only")
    if not isinstance(uri, str) or urlsplit(uri).netloc not in ("", "localhost"):
        raise FileNotFoundError
    folder = resolve_sidecar_uri(uri)
    if folder is None:
        raise FileNotFoundError
    folder = folder.resolve(strict=True)
    archive = root / "__parsed__"
    if folder.parent not in (archive, root):
        raise FileNotFoundError
    blocks = list(folder.glob("*.blocks.jsonl"))
    if len(blocks) != 1:
        raise FileNotFoundError
    with _open_artifact(blocks[0]) as stream:
        record = json.loads(stream.readline(65536))
    if not isinstance(record, dict) or record.get("type") != "meta" or record.get("doc_id") != document_id:
        raise FileNotFoundError
    if archive.resolve(strict=True) != archive:
        raise FileNotFoundError
    # A numbered collision might be a separate indexed input or a later revision.
    candidates = [p for p in archive.iterdir()
                  if p.suffix.lower() == ".pdf" and filename in _archived_file_readings(p.name)]
    live = root / filename
    if len(candidates) != 1 or candidates[0].name != filename or live.exists() or live.is_symlink():
        if candidates or live.exists() or live.is_symlink():
            raise HTTPException(409, "Multiple or ambiguous archive versions; refusing to guess")
        raise FileNotFoundError
    with _open_artifact(candidates[0]) as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Original exceeds the 12 MiB MCP limit")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "Archived file is not a PDF")
    return data


def register_original_route(router: APIRouter, rag, input_dir):
    root = Path(input_dir).resolve()

    @router.get("/{document_id}/original", summary="Get original archived PDF bytes", response_class=Response)
    async def get_document_file(document_id: Annotated[str, PathParameter(pattern=DOC_ID)]):
        statuses, doc = await asyncio.gather(
            rag.doc_status.get_full_docs_by_ids([document_id], strict=True),
            rag.full_docs.get_by_id(document_id),
        )
        status = statuses.get(document_id)
        if not doc or status is None or status.status != "processed" or (status.metadata or {}).get("is_duplicate"):
            raise HTTPException(404, "Document not found")
        try:
            data = await asyncio.to_thread(load_original, root, document_id, status.file_path, doc.get("sidecar_location"))
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(404, "Original PDF not found") from exc
        return Response(data, media_type="application/pdf", headers={
            "Content-Disposition": "attachment; filename*=UTF-8''" + quote(status.file_path, safe=""),
            "X-Content-SHA256": hashlib.sha256(data).hexdigest(),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        })

