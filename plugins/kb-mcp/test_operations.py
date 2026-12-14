from copy import deepcopy

import pytest

from operations import OPERATIONS, OAUTH_OPERATION, load_contract


@pytest.fixture
def openapi():
    paths = {}
    for method, path in [(op.method, op.path) for op in OPERATIONS] + [OAUTH_OPERATION]:
        paths.setdefault(path, {})[method] = {}
    return {"paths": paths, "components": {"schemas": {}}}


def test_known_non_mcp_routes_do_not_extend_tool_contract(openapi):
    expected = load_contract(openapi)
    upgraded = deepcopy(openapi)
    for path in ("/webui", "/webui/", "/workspace", "/workspace/"):
        upgraded["paths"][path] = {"get": {}}
    upgraded["paths"]["/documents/query_cache"] = {"delete": {}}
    assert load_contract(upgraded) == expected


def test_unknown_operations_still_fail_closed(openapi):
    openapi["paths"]["/documents/query_cache"] = {"post": {}}
    with pytest.raises(ValueError, match="query_cache"):
        load_contract(openapi)


def test_missing_required_operations_still_fail_closed(openapi):
    del openapi["paths"]["/query"]
    with pytest.raises(ValueError, match="/query"):
        load_contract(openapi)
