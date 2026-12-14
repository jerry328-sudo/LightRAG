import json

import httpx
import pytest

import app as gateway_app
import operations as operations_module
from auth import OAuthProvider, Records
from gateway import KNOWLEDGE_BASES
from operations import OPERATIONS

pytestmark = pytest.mark.offline
NAMES = {
    "upload_document", "get_document_status", "ask_kb", "ask_kb_stream",
    "retrieve_kb_data",
}


@pytest.mark.parametrize("scoped_upstream", [True, False])
async def test_mcp_tools_via_streamable_http(tmp_path, monkeypatch, scoped_upstream):
    origin = "https://kb.example"
    state = tmp_path / "oauth.sqlite3"
    provider = OAuthProvider(origin, Records(state))
    token = provider.issue("fixture-client", "editor", ["kb:read", "kb:write"])
    reader = provider.issue("fixture-client", "reader", ["kb:read"])
    operations = tuple(op for op in OPERATIONS if op.name in NAMES)
    monkeypatch.setattr(gateway_app, "OPERATIONS", operations)
    monkeypatch.setattr(operations_module, "OPERATIONS", operations)
    keys = {kb: f"key-{kb}" for kb in KNOWLEDGE_BASES}
    payloads = []
    status_reads = {}
    query_fields = {"query": {"type": "string"}, "mode": {"type": "string"}}
    if scoped_upstream:
        query_fields.update({
            "doc_ids": {"type": "array", "items": {"type": "string"}},
            "include_retrieval_diagnostics": {"type": "boolean"},
        })
    query_model = {
        "type": "object", "properties": query_fields, "required": ["query"],
    }
    paths = {"/login": {"post": {"summary": "Login"}}}
    for op in operations:
        details = {"summary": op.name}
        if op.path.startswith("/query"):
            details["requestBody"] = {"required": True, "content": {
                "application/json": {"schema": {"$ref": "#/components/schemas/Query"}},
            }}
        if op.name == "get_document_status":
            details["parameters"] = [{
                "name": "track_id", "in": "path", "required": True,
                "schema": {"type": "string"},
            }]
        paths[op.path] = {op.method: details}

    async def upstream(request):
        path = request.url.path
        if request.url.host == "files.oaiusercontent.com":
            return httpx.Response(200, content=b"test fixture")
        if path.endswith("/openapi.json"):
            return httpx.Response(200, json={
                "paths": paths, "components": {"schemas": {"Query": query_model}},
            })
        assert request.headers["X-API-Key"] == keys["lead-acid"]
        if path.endswith("/documents/upload"):
            body = await request.aread()
            if b"duplicate.pdf" in body:
                return httpx.Response(409, json={"detail": "Duplicate"})
            track = "failed-id" if b"broken.pdf" in body else "ok-id"
            return httpx.Response(200, json={"status": "success", "track_id": track})
        if "/track_status/" in path:
            track = path.split("/")[-1]
            assert not request.url.query
            status_reads[track] = status_reads.get(track, 0) + 1
            if track == "failed-id":
                return httpx.Response(200, json={"track_id": track, "documents": [
                    {"id": "failed-doc", "status": "failed", "error": "parser error"},
                ]})
            rows = [] if track == "pending-id" else [{
                "id": "indexed-doc", "status": "processed", "error": None,
            }]
            return httpx.Response(200, json={"track_id": track, "documents": rows})
        body = json.loads(request.content)
        payloads.append(body)
        if body.get("doc_ids") == ["missing-id"]:
            return httpx.Response(400, json={"detail": "Document not found"})
        docs = body.get("doc_ids") or ["unscoped"]
        response = {"status": "success", "data": {"chunks": [
            {"document_id": doc_id, "chunk_id": "chunk-" + doc_id,
             "content": "Evidence " + doc_id, "file_path": doc_id + ".pdf"}
            for doc_id in docs
        ]}}
        if body.get("include_retrieval_diagnostics"):
            response["metadata"] = {"retrieval_diagnostics": {"stages": {
                "final_context": ["chunk-" + doc_id for doc_id in docs],
            }}}
        return httpx.Response(200, json=response)

    app = gateway_app.create_app(
        origin=origin, state_path=state, api_keys=keys, admin_users=set(),
        upstream_transport=httpx.MockTransport(upstream),
    )
    headers = {"Authorization": "Bearer " + token.access_token, "Accept": "application/json, text/event-stream"}
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url=origin, headers=headers,
    ) as client:
        async def rpc(method, params=None, extra_headers=None):
            request = {"id": 1, "jsonrpc": "2.0", "method": method}
            if params is not None:
                request["params"] = params
            reply = await client.post("/mcp", json=request, headers=extra_headers)
            assert reply.status_code == 200
            return reply.json()["result"]

        async def call(name, args, extra_headers=None):
            return await rpc("tools/call", {
                "name": name, "arguments": {"kb": "lead-acid", **args},
            }, extra_headers)

        tools = {item["name"]: item for item in (await rpc("tools/list"))["tools"]}
        assert tools["upload_document"]["_meta"]["openai/fileParams"] == ["file", "files"]
        props = tools["search_kb"]["inputSchema"]["properties"]
        assert ("doc_ids" in props) is scoped_upstream
        query = {"query": "When was the cell recharged?"}
        assert not (await call("retrieve_kb_data", {"body": query})).get("isError")
        for name in ("retrieve_kb_data", "ask_kb", "ask_kb_stream"):
            body = {**query, "doc_ids": ["paper", "abstract"]}
            if name == "retrieve_kb_data":
                body["include_retrieval_diagnostics"] = True
            result = await call(name, {"body": body})
            if not scoped_upstream:
                assert result["isError"]
                continue
            assert not result.get("isError")
            assert payloads[-1]["mode"] == "naive"
            assert payloads[-1]["doc_ids"] == ["paper", "abstract"]
            if name == "retrieve_kb_data":
                data = result["structuredContent"]
                assert data["metadata"]["retrieval_diagnostics"]["stages"]["final_context"] == [
                    "chunk-paper", "chunk-abstract",
                ]
        if scoped_upstream:
            before = len(payloads)
            for doc_args in ({"doc_ids": []}, {"doc_ids": ["paper"], "mode": "mix"}):
                assert (await call("retrieve_kb_data", {"body": {**query, **doc_args}}))["isError"]
            assert len(payloads) == before
            assert (await call("search_kb", {**query, "doc_ids": ["missing-id"]}))["isError"]
            result = await call("search_kb", {**query, "doc_ids": ["abstract"]})
            assert [r["title"] for r in result["structuredContent"]["results"]] == ["abstract.pdf"]
        if not scoped_upstream:
            assert payloads == [query]

        def file(name):
            return {"file_name": name, "file_id": name,
                    "download_url": "https://files.oaiusercontent.com/" + name}

        no_write = {"Authorization": "Bearer " + reader.access_token}
        assert (await call("upload_document", {"file": file("legacy.pdf")}, no_write))["isError"]
        assert (await call("upload_document", {"file": file("legacy.pdf")}))["structuredContent"] == {
            "status": "success", "track_id": "ok-id",
        }
        assert not status_reads
        args = {"files": [file("ok.pdf"), file("duplicate.pdf"), file("broken.pdf")], "wait": True}
        result = (await call("upload_document", args))["structuredContent"]
        assert result["status"] == "partial_success"
        assert (result["accepted_count"], result["indexed_count"]) == (2, 1)
        one, two, three = result["files"]
        assert one["wait_status"] == "processed"
        assert two["http_status"] == 409
        assert three["index_status"]["documents"][0]["error"] == "parser error"
        pending = (await call("get_document_status", {
            "track_id": "pending-id", "wait": True, "wait_timeout_seconds": 1,
        }))["structuredContent"]
        assert pending["wait_status"] == "timed_out"
        assert pending["track_id"] == "pending-id"
