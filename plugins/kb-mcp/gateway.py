"""Requests to the existing LightRAG instances and ChatGPT attachment transfer."""

import asyncio
import base64
import json
import hashlib
import re
import tempfile
from pathlib import PurePath
from urllib.parse import quote, unquote, urlsplit

import httpx

KNOWLEDGE_BASES = {
    "battery-life": "http://127.0.0.1:9621/battery-life",
    "lead-acid": "http://127.0.0.1:9622/lead-acid",
    "ml-papers": "http://127.0.0.1:9624/ml-papers",
}
MAX_UPLOAD = 100 * 1024 * 1024
MAX_RESPONSE = 8 * 1024 * 1024
MAX_ORIGINAL = 12 * 1024 * 1024
ORIGINAL_ID_PATTERN = r"^doc-[0-9a-f]{32}$"


class GatewayError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class LightRAGGateway:
    def __init__(self, http, api_keys, origin):
        self.http = http
        self.keys = api_keys
        self.origin = origin

    async def authenticate(self, username, password, kb="battery-life"):
        response = await self.http.post(
            KNOWLEDGE_BASES[kb] + "/login",
            data={"username": username, "password": password},
            timeout=8,
        )
        if response.status_code == 429:
            raise GatewayError(429, "Too many sign-in attempts.")
        if response.status_code >= 500:
            raise GatewayError(502, "LightRAG sign-in is temporarily unavailable.")
        if response.status_code != 200:
            return False
        data = response.json()
        return bool(data.get("access_token")) and data.get("auth_mode") != "disabled"

    async def request(self, kb, method, path, *, body=None, query=None, files=None):
        url = KNOWLEDGE_BASES[kb] + path
        try:
            async with self.http.stream(
                method, url, json=body, params=query, files=files,
                headers={"X-API-Key": self.keys[kb]},
            ) as response:
                content_type = response.headers.get("content-type", "").split(";", 1)[0]
                buffer = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(buffer) + len(chunk) > MAX_RESPONSE:
                        raise GatewayError(413, "LightRAG returned too much data. Request a shorter answer or fewer results.")
                    buffer.extend(chunk)
                status = response.status_code
                location = response.headers.get("location")
        except httpx.TimeoutException as error:
            raise GatewayError(504, "LightRAG timed out. Check status before retrying a write.") from error
        except httpx.HTTPError as error:
            raise GatewayError(502, "The LightRAG instance is unavailable.") from error

        if status >= 400:
            if status >= 500:
                raise GatewayError(status, "LightRAG could not complete the operation.")
            try:
                detail = json.loads(buffer).get("detail")
            except (ValueError, AttributeError):
                detail = None
            if isinstance(detail, list):
                detail = "; ".join(
                    " / ".join(map(str, item.get("loc", []))) + ": " + item.get("msg", "invalid input")
                    for item in detail if isinstance(item, dict)
                )
            raise GatewayError(status, detail[:2000] if isinstance(detail, str) else "LightRAG rejected the request.")

        if 300 <= status < 400:
            if path == "/" and location and location.startswith("/"):
                return {"url": self.origin + f"/{kb}/webui/"}
            raise GatewayError(502, "LightRAG returned an unexpected redirect.")
        if not buffer:
            return {"status": status}
        if content_type in {"application/x-ndjson", "application/ndjson"}:
            try:
                return {"lines": [json.loads(line) for line in buffer.splitlines() if line.strip()]}
            except ValueError as error:
                raise GatewayError(502, "LightRAG returned an invalid response stream.") from error
        if content_type == "application/json":
            try:
                payload = json.loads(buffer)
            except ValueError as error:
                raise GatewayError(502, "LightRAG returned invalid JSON.") from error
            if path == "/auth-status" and isinstance(payload, dict):
                payload.pop("access_token", None)
            return payload
        if path.startswith("/ui/customization/assets/"):
            return {"content_type": content_type, "data_base64": base64.b64encode(buffer).decode("ascii")}
        raise GatewayError(502, "LightRAG returned an unexpected content type.")

    async def get_original(self, kb, document_id):
        if kb not in KNOWLEDGE_BASES or not re.fullmatch(ORIGINAL_ID_PATTERN, document_id):
            raise GatewayError(400, "Invalid knowledge base or document ID.")
        url = KNOWLEDGE_BASES[kb] + f"/documents/{document_id}/original"
        data = bytearray()
        try:
            async with self.http.stream("GET", url, headers={"X-API-Key": self.keys[kb]}, timeout=20) as reply:
                errors = {404: "Original PDF not found in this knowledge base.",
                          409: "Original archive has ambiguous versions.",
                          413: "Original PDF exceeds the 12 MiB limit.",
                          415: "Original is not an eligible PDF."}
                if reply.status_code in errors:
                    raise GatewayError(reply.status_code, errors[reply.status_code])
                if reply.status_code != 200 or reply.headers.get("content-type", "").split(";", 1)[0] != "application/pdf":
                    raise GatewayError(502, "The knowledge base did not return an original PDF.")
                async for block in reply.aiter_bytes():
                    if len(data) + len(block) > MAX_ORIGINAL:
                        raise GatewayError(413, "Original PDF exceeds the 12 MiB limit.")
                    data.extend(block)
                sha = hashlib.sha256(data).hexdigest()
                if not data.startswith(b"%PDF-") or sha != reply.headers.get("x-content-sha256"):
                    raise GatewayError(502, "The original PDF failed integrity verification.")
                disposition = reply.headers.get("content-disposition", "")
                name = unquote(disposition.partition("filename*=UTF-8''")[2]) or document_id + ".pdf"
        except httpx.TimeoutException as error:
            raise GatewayError(504, "The original PDF request timed out.") from error
        except httpx.HTTPError as error:
            raise GatewayError(502, "The knowledge base is unavailable.") from error
        name = PurePath(name).name
        return {"document_id": document_id, "kb": kb, "file_name": name,
                "mime_type": "application/pdf", "size_bytes": len(data), "sha256": sha}, bytes(data)

    async def wait_for_document(self, kb, track_id, options):
        timeout = options.get("wait_timeout_seconds", 15)
        if type(timeout) is not int or not 1 <= timeout <= 20:
            raise GatewayError(400, "wait_timeout_seconds must be between 1 and 20.")
        path = "/documents/track_status/" + quote(track_id, safe="")
        latest = {"track_id": track_id}
        try:
            async with asyncio.timeout(timeout):
                while True:
                    latest = await self.request(kb, "get", path)
                    docs = latest.get("documents") or []
                    states = {doc.get("status") for doc in docs}
                    if states and states <= {"processed", "failed"}:
                        outcome = "failed" if "failed" in states else "processed"
                        return {**latest, "wait_status": outcome}
                    await asyncio.sleep(1)
        except TimeoutError:
            return {**latest, "wait_status": "timed_out"}

    async def upload_request(self, kb, options):
        from operations import MAX_BATCH_FILES

        single = "file" in options
        if single == ("files" in options):
            raise GatewayError(400, "Provide exactly one of file or files.")
        wait = options.get("wait", False)
        timeout = options.get("wait_timeout_seconds", 15)
        if type(timeout) is not int or not 1 <= timeout <= 20:
            raise GatewayError(400, "wait_timeout_seconds must be between 1 and 20.")
        if single and not wait:
            return await self.upload(kb, options["file"])
        files = [options["file"]] if single else options["files"]
        if not isinstance(files, list) or not 1 <= len(files) <= MAX_BATCH_FILES:
            raise GatewayError(400, f"Provide 1 to {MAX_BATCH_FILES} attachments.")
        transfers = asyncio.Semaphore(2)

        async def submit(index, attachment):
            entry = {"index": index, "file_name": attachment.get("file_name"),
                     "file_id": attachment.get("file_id")}
            try:
                async with transfers:
                    receipt = await self.upload(kb, attachment)
            except GatewayError as error:
                if single:
                    raise
                return {**entry, "status": "upload_error",
                        "http_status": error.status, "error": str(error)}
            return {**entry, **receipt}

        async def poll(entry):
            track_id = entry.get("track_id")
            if entry.get("status") != "success" or not track_id:
                return entry
            try:
                state = await self.wait_for_document(kb, track_id, options)
            except GatewayError as error:
                return {**entry, "wait_status": "status_error",
                        "wait_error": str(error), "wait_http_status": error.status}
            return {**entry, "wait_status": state["wait_status"], "index_status": state}

        entries = await asyncio.gather(*(submit(i, f) for i, f in enumerate(files)))
        if wait:
            entries = await asyncio.gather(*(poll(entry) for entry in entries))
        if single:
            entry = entries[0]
            return {k: v for k, v in entry.items() if k not in {"index", "file_name", "file_id"}}
        accepted = sum(entry.get("status") == "success" for entry in entries)
        indexed = sum(entry.get("wait_status") == "processed" for entry in entries)
        status = "success" if (indexed if wait else accepted) == len(entries) else (
            "partial_success" if accepted else "failure"
        )
        return {"status": status, "files": entries, "accepted_count": accepted,
                **({"indexed_count": indexed} if wait else {})}

    async def upload(self, kb, file):
        url = urlsplit(file["download_url"])
        if (
            url.scheme != "https" or url.username or url.password
            or not url.hostname or not url.hostname.endswith(".oaiusercontent.com")
            or url.netloc.lower() not in {url.hostname, f"{url.hostname}:443"}
        ):
            raise GatewayError(400, "Use a ChatGPT attachment from its file transfer service.")
        filename = file.get("file_name") or PurePath(url.path).name
        if not filename or filename in {".", ".."} or any(c in filename for c in "/\\\r\n\0"):
            raise GatewayError(400, "The attachment has an invalid filename.")
        try:
            with tempfile.TemporaryFile() as spool:
                async with self.http.stream("GET", file["download_url"], timeout=30) as response:
                    if response.status_code != 200:
                        raise GatewayError(400, "ChatGPT could not supply this attachment. Select it again.")
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_UPLOAD:
                            raise GatewayError(413, "This file exceeds LightRAG's 100 MiB upload limit.")
                        spool.write(chunk)
                    media_type = file.get("mime_type") or response.headers.get("content-type", "application/octet-stream")
                spool.seek(0)
                return await self.request(kb, "post", "/documents/upload", files={"file": (filename, spool, media_type)})
        except httpx.HTTPError as error:
            raise GatewayError(502, "Could not transfer the ChatGPT attachment.") from error
