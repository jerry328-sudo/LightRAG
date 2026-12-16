"""Only confirmed, sustained MinerU cloud queueing selects paid DocMind."""
import math
import os
import time

from lightrag.parser.external.mineru.client import official_poll_observer
from lightrag.parser.routing import decode_parse_engine
from lightrag.utils import logger

from . import configured
from .client import check_cancelled
from .parser import DocMindParser, signature


class MinerUQueueExpired(Exception):
    """Raised solely by the enabled per-PDF queue observer."""


class QueueWait:
    def __init__(self, seconds, event, clock=time.monotonic):
        self.seconds = seconds
        self.event = event
        self.clock = clock
        self.pending_since = None

    def __call__(self, state):
        check_cancelled(self.event)
        if state != "pending":
            self.pending_since = None
            return
        now = self.clock()
        if self.pending_since is None:
            self.pending_since = now
        elif now - self.pending_since >= self.seconds:
            raise MinerUQueueExpired()


async def parse_with_fallback(ctx, primary):
    _, params, errors = decode_parse_engine((ctx.content_data or {}).get("parse_engine"))
    if (
        not configured() or params or errors
        or os.getenv("MINERU_API_MODE", "local").strip().lower() != "official"
        or ctx.source_path("mineru").suffix.lower() != ".pdf"
        or os.getenv("MINERU_PAGE_RANGES", "").strip()
    ):
        return await primary(ctx)
    seconds = float(os.getenv("LIGHTRAG_MINERU_QUEUE_FALLBACK_SECONDS", "300"))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("LIGHTRAG_MINERU_QUEUE_FALLBACK_SECONDS must be positive and finite")
    check_cancelled(ctx.pipeline_cancel_event)
    source = ctx.resolve("mineru")
    if not source.source_path.is_file():
        return await primary(ctx)
    journal = source.parsed_dir / ".docmind" / signature(source.source_path) / "job.json"
    if journal.exists():
        # Resume the same paid job after a process restart or failed download.
        logger.info("[docmind] resuming existing fallback doc_id=%s", ctx.doc_id)
        return await DocMindParser().parse(ctx)
    token = official_poll_observer.set(QueueWait(seconds, ctx.pipeline_cancel_event))
    try:
        return await primary(ctx)
    except MinerUQueueExpired:
        logger.info(
            "[docmind] MinerU pending for %.0fs; fallback doc_id=%s", seconds, ctx.doc_id
        )
    finally:
        official_poll_observer.reset(token)
    check_cancelled(ctx.pipeline_cancel_event)
    return await DocMindParser().parse(ctx)
