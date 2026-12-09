import httpx
import pytest

import app as gateway_app
from auth import OAuthProvider, Records


pytestmark = pytest.mark.offline


async def test_search_kb_and_fetch_preserve_extracted_image_identity(tmp_path, monkeypatch):
    origin = "https://kb.example"
    state = tmp_path / "oauth.sqlite3"
    token = OAuthProvider(origin, Records(state)).issue("fixture-client", "reader", ["kb:read"])
    monkeypatch.setattr(gateway_app, "OPERATIONS", ())
    monkeypatch.setattr(gateway_app, "load_contract", lambda _: {})
    api_keys = {
        "battery-life": "fixture-battery-key",
        "lead-acid": "fixture-lead-key",
        "ml-papers": "fixture-ml-key",
    }

    def upstream(request):
        if request.url.path.endswith("/openapi.json"):
            return httpx.Response(200, json={"paths": {}})
        assert request.url.path.endswith("/query/data")
        kb = request.url.path.split("/")[1]
        assert request.headers["X-API-Key"] == api_keys[kb]
        chunks = [
            {
                "file_path": "cell-study.pdf", "content": "Impedance spectra description",
                "chunk_id": "drawing-chunk", "document_id": "doc-study", "image_id": "im-spectrum",
            },
            {"file_path": "notes.pdf", "content": "Ordinary text", "chunk_id": "text-chunk"},
        ] if kb == "battery-life" else [
            {"file_path": f"{kb}-study.pdf", "content": f"Excerpt from {kb}", "chunk_id": f"{kb}-chunk"},
        ]
        return httpx.Response(200, json={"data": {"chunks": chunks}})

    app = gateway_app.create_app(
        origin=origin,
        state_path=state,
        api_keys=api_keys,
        admin_users=set(),
        upstream_transport=httpx.MockTransport(upstream),
    )
    headers = {"Authorization": "Bearer " + token.access_token, "Accept": "application/json, text/event-stream"}
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url=origin, headers=headers,
    ) as client:
        async def call(name, arguments):
            response = await client.post("/mcp", json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            })
            assert response.status_code == 200
            result = response.json()["result"]
            assert not result.get("isError")
            return result["structuredContent"]

        query = {"query": "cell impedance"}
        image, text = (await call("search_kb", {"kb": "battery-life", **query}))["results"]
        assert image["document_id"] == "doc-study" and image["image_id"] == "im-spectrum"
        assert set(text) == {"id", "title", "url"}
        excerpt = await call("fetch", {"id": image["id"]})
        assert excerpt["text"] == "Impedance spectra description"
        assert excerpt["metadata"] == {
            "kb": "battery-life", "chunk_id": "drawing-chunk",
            "document_id": "doc-study", "image_id": "im-spectrum",
        }

        listed_tools = await client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 2, "method": "tools/list",
        })
        assert listed_tools.status_code == 200
        search_kb = next(tool for tool in listed_tools.json()["result"]["tools"] if tool["name"] == "search_kb")
        assert set(search_kb["inputSchema"]["properties"]["kb"]["enum"]) == set(api_keys)
        ml_hits = (await call("search_kb", {"kb": "ml-papers", **query}))["results"]
        assert [hit["title"] for hit in ml_hits] == ["ml-papers-study.pdf"]

        hits = (await call("search", query))["results"]
        assert [hit["title"] for hit in hits] == [
            "cell-study.pdf", "notes.pdf", "lead-acid-study.pdf", "ml-papers-study.pdf",
        ]
        image = hits[0]
        assert set(image) == {"id", "title", "url"}
        assert (await call("fetch", {"id": image["id"]}))["metadata"] == excerpt["metadata"]
