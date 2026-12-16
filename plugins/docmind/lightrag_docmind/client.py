"""DocMind basic, with recoverable paid task state and bounded pagination."""
import json
import os
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import CREDENTIAL_NAMES

ENDPOINT = "docmind-api.cn-hangzhou.aliyuncs.com"
OUTPUTS = ("markdown", "visualLayoutInfo")
PAGE_BATCH = 300
MAX_LAYOUTS = 300_000
MAX_RESULT_BYTES = 64 * 1024 * 1024
TERMINAL_OK = {"success", "succeeded", "completed", "finished", "done"}
TERMINAL_BAD = {"fail", "failed", "error", "cancelled", "canceled"}


def check_cancelled(event):
    if event is not None and event.is_set():
        import asyncio
        raise asyncio.CancelledError()


def field(obj, name, default=None):
    return next(
        (v for k, v in obj.items() if k.casefold() == name.casefold()), default
    ) if isinstance(obj, dict) else default


def atomic_json(path, data):
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def page_sizes(status):
    sizes = {}
    for result in field(status, "outputFormatResult") or []:
        for page in field(result, "pages") or []:
            idx = field(page, "pageIdCurDoc")
            w, h = field(page, "imageWidth"), field(page, "imageHeight")
            if all(type(x) is int for x in (idx, w, h)) and idx >= 0 and w > 0 and h > 0:
                if idx in sizes and sizes[idx] != (w, h):
                    raise ValueError("DocMind supplied conflicting page dimensions")
                sizes[idx] = (w, h)
    return sizes


class DocMindClient:
    def __init__(self):
        from alibabacloud_docmind_api20220711.client import Client
        from alibabacloud_docmind_api20220711 import models
        from alibabacloud_tea_openapi.models import Config
        from alibabacloud_tea_util.models import RuntimeOptions

        self.models = models
        self.runtime = RuntimeOptions(autoretry=False, connect_timeout=10_000, read_timeout=45_000)
        ak, secret = (os.environ[name] for name in CREDENTIAL_NAMES)
        self.sdk = Client(Config(
            endpoint=ENDPOINT, access_key_id=ak, access_key_secret=secret
        ))

    @staticmethod
    def _call(method, *args):
        try:
            response = method(*args)
            body = response.body.to_map()
            code = field(body, "code")
            if code is not None and str(code).lower() not in {"200", "success", "ok"}:
                raise ValueError("Unexpected API response code")
            data = field(body, "data", {})
            return json.loads(data) if isinstance(data, str) else data
        except Exception as exc:
            # SDK exceptions can contain signed URLs and headers. Do not log them.
            code = str(getattr(exc, "code", "") or "")
            safe = code if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", code) else type(exc).__name__
            raise RuntimeError(f"DocMind {method.__name__} failed ({safe})") from None

    def submit(self, path):
        with path.open("rb") as pdf:
            request = self.models.SubmitDocParserJobAdvanceRequest(
                file_name="document.pdf",
                file_url_object=pdf,
                llm_enhancement=False,
                formula_enhancement=False,
                output_format=list(OUTPUTS),
            )
            data = self._call(self.sdk.submit_doc_parser_job_advance, request, self.runtime)
        job = field(data, "id")
        if not isinstance(job, str) or not job.strip():
            raise RuntimeError("DocMind submission response contained no job ID")
        return job

    def status(self, job):
        request = self.models.QueryDocParserStatusRequest(id=job)
        return self._call(self.sdk.query_doc_parser_status_with_options, request, self.runtime)

    def layouts(self, job, offset):
        request = self.models.GetDocParserResultRequest(
            id=job, layout_num=offset, layout_step_size=PAGE_BATCH
        )
        data = self._call(self.sdk.get_doc_parser_result_with_options, request, self.runtime)
        rows = field(data, "layouts")
        if not isinstance(rows, list) or len(rows) > PAGE_BATCH:
            raise RuntimeError("DocMind returned an invalid layout page")
        return rows

    def collect(self, path, journal, event, timeout=900):
        check_cancelled(event)
        if path.stat().st_size > 150_000_000:
            raise ValueError("DocMind PDF exceeds the 150 MB limit")
        try:
            # Durable marker precedes network submission. Ambiguous failures require
            # operator reconciliation; a routine retry must not double-bill.
            with journal.open("x", encoding="utf-8") as f:
                f.write('{"stage":"submitting"}')
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            record = json.loads(journal.read_text(encoding="utf-8"))
            job = record.get("job")
            if not job:
                raise RuntimeError("Existing DocMind submission has no job ID; reconcile it before resubmitting")
        else:
            job = self.submit(path)
            atomic_json(journal, {"stage": "submitted", "job": job})
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            check_cancelled(event)
            status = self.status(job)
            name = str(field(status, "status", "")).lower()
            if name in TERMINAL_OK:
                break
            if name in TERMINAL_BAD:
                raise RuntimeError("DocMind reported terminal failure; no automatic resubmission")
            if event is None:
                time.sleep(3)
            else:
                event.wait(3)
        else:
            raise TimeoutError("DocMind still processing; rerun to resume the same job")
        layouts, seen, payload_bytes = [], set(), 0
        for offset in range(0, MAX_LAYOUTS + PAGE_BATCH, PAGE_BATCH):
            check_cancelled(event)
            batch = self.layouts(job, offset)
            for row in batch:
                key = (field(row, "pageNum"), field(row, "index"))
                if key in seen:
                    raise ValueError("DocMind repeated a layout while paging; refusing partial result")
                seen.add(key)
            layouts.extend(batch)
            payload_bytes += len(json.dumps(batch, ensure_ascii=False).encode("utf-8"))
            if payload_bytes > MAX_RESULT_BYTES or len(layouts) > MAX_LAYOUTS:
                raise ValueError("DocMind layout result exceeded local bounds")
            if len(batch) < PAGE_BATCH:
                break
        else:
            raise ValueError("DocMind result exceeded the layout count bound")
        if not layouts:
            raise ValueError("DocMind returned no layouts")
        declared = field(status, "paragraphCount")
        # This counter includes extra objects in some engine versions. Report the
        # provider metadata and never use it as an offset or as text content.
        return layouts, page_sizes(status), declared
