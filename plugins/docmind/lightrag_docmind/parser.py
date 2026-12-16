"""Use the existing MinerU reader and native LightRAG sidecar format."""
import asyncio
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from lightrag.constants import FULL_DOCS_FORMAT_LIGHTRAG
from lightrag.parser.base import BaseParser, ParseResult
from lightrag.parser.external.mineru.ir_builder import MinerUIRBuilder
from lightrag.sidecar import write_sidecar
from lightrag.sidecar.ir import IRPosition
from lightrag.utils_pipeline import make_lightrag_doc_content, sidecar_uri_for

from . import configured
from .client import ENDPOINT, OUTPUTS, DocMindClient, check_cancelled
from .layout import make_bundle
from .table_source import attach_source_crops

# Keep paid-job identity stable across adapter-only bundle changes.
JOB_KEY_VERSION = 1
BUNDLE_VERSION = 4


def signature(path):
    h = hashlib.sha256(json.dumps([ENDPOINT, OUTPUTS, "basic", JOB_KEY_VERSION]).encode())
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def _local_read(bundle, name):
    items = json.loads((bundle/"content_list.json").read_text(encoding="utf-8"))
    for item in items:
        if img := item.get("img_path"):
            ref = Path(img)
            if ref.is_absolute() or ".." in ref.parts or not (bundle/ref).is_file():
                raise ValueError("DocMind normalized bundle has a missing or invalid image")
    ir = MinerUIRBuilder().normalize_from_workdir(bundle,document_name=name)
    by_ref = {}
    for i, item in enumerate(items):
        if pos := item.get("docmind_caption_position"):
            by_ref[f"content_list.json#/{i}"] = IRPosition(
                type="bbox", anchor=str(pos["page_idx"] + 1),
                range=[float(v) for v in pos["bbox"]],
            )
    # Append the true caption page to the drawing's owning block using the
    # existing bbox contract. The caption text already lives in the drawing;
    # adding a separate plain-text block would index it twice.
    for block in ir.blocks:
        for drawing in block.drawings:
            if pos := by_ref.get(drawing.self_ref):
                if pos not in block.positions:
                    block.positions.append(pos)
    attach_source_crops(ir, items, bundle)
    return ir


def _publish(ir, parsed, doc_id):
    # Stage complete output before touching canonical sidecars; keep the
    # paid-job journal and normalized cache in the .parsed directory.
    with TemporaryDirectory(prefix=".docmind-stage-",dir=parsed) as tmp:
        stage = Path(tmp)
        result = write_sidecar(
            ir, parsed_dir=stage, doc_id=doc_id, engine="docmind", clean_parsed_dir=False
        )
        if not result["content"].strip():
            raise ValueError("DocMind returned no usable document content")
        outputs = list(stage.iterdir())
        backup = stage/"previous"
        backup.mkdir()
        published = []
        try:
            for previous in parsed.glob(f"{Path(ir.document_name).stem}.*"):
                if previous.name.endswith((".blocks.jsonl",".blocks.assets",".tables.json",
                                           ".drawings.json",".equations.json",".meta.json")):
                    previous.rename(backup/previous.name)
            for artifact in outputs:
                dst = parsed/artifact.name
                if dst.exists():
                    dst.rename(backup/dst.name)
                artifact.rename(dst)
                published.append(dst)
        except BaseException:
            for artifact in published:
                artifact.rename(stage/artifact.name)
            for previous in backup.iterdir():
                previous.rename(parsed/previous.name)
            raise
        result["blocks_path"] = str(parsed/Path(result["blocks_path"]).name)
        return result


class DocMindParser(BaseParser):
    engine_name = "docmind"

    @staticmethod
    def _prepare(ctx, source):
        event = ctx.pipeline_cancel_event
        check_cancelled(event)
        key = signature(source.source_path)
        cache = source.parsed_dir/".docmind"/key
        cache.mkdir(mode=0o700,parents=True,exist_ok=True)
        bundle = cache/f"bundle-v{BUNDLE_VERSION}"
        cached = bundle.is_dir()
        if not cached:
            layouts,sizes,_ = DocMindClient().collect(source.source_path,cache/"job.json",event)
            with TemporaryDirectory(prefix="convert-",dir=cache) as tmp:
                staging = Path(tmp)/"bundle"
                make_bundle(layouts,sizes,source.source_path,staging,event)
                _local_read(staging,source.document_name)
                try:
                    staging.rename(bundle)
                except OSError:
                    if not bundle.is_dir():
                        raise
        ir = _local_read(bundle,source.document_name)
        warnings = json.loads((bundle/"warnings.json").read_text(encoding="utf-8"))
        check_cancelled(event)
        return _publish(ir,source.parsed_dir,ctx.doc_id), cached, warnings

    async def parse(self, ctx):
        if not configured():
            raise RuntimeError("DocMind is disabled or missing credentials/pdftoppm")
        from lightrag.parser.routing import decode_parse_engine
        _, params, errors = decode_parse_engine((ctx.content_data or {}).get("parse_engine"))
        if params or errors:
            raise ValueError("DocMind basic does not accept per-document parser options")
        source = ctx.resolve(self.engine_name)
        if source.source_path.suffix.lower() != ".pdf":
            raise ValueError("DocMind plugin currently supports PDF only")
        result,cached,warnings = await asyncio.to_thread(self._prepare,ctx,source)
        check_cancelled(ctx.pipeline_cancel_event)
        await ctx.rag._persist_parsed_full_docs(
            ctx.doc_id,{
                "content":make_lightrag_doc_content(result["content"]),
                "file_path":ctx.file_path,
                "parse_format":FULL_DOCS_FORMAT_LIGHTRAG,
                "sidecar_location":sidecar_uri_for(source.parsed_dir),
                "parse_engine":self.engine_name,
                "update_time":int(time.time()),
            }
        )
        await ctx.archive_source(str(source.source_path))
        return ParseResult(doc_id=ctx.doc_id,file_path=ctx.file_path,
                           parse_format=FULL_DOCS_FORMAT_LIGHTRAG,
                           content=result["content"],blocks_path=result["blocks_path"],
                           parse_engine=self.engine_name,parse_stage_skipped=cached,
                           parse_warnings=warnings or None)
