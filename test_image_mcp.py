import json
import shlex
import sys

import pytest

from pipeline.image_mcp import ImageMCPClient, MCPError, connection_status


@pytest.fixture
def fake_mcp(tmp_path, monkeypatch):
    script = tmp_path / "image_mcp.py"
    script.write_text('''import json,sys,time
for line in sys.stdin:
    msg=json.loads(line)
    if 'id' not in msg:
        continue
    if msg['method']=='initialize':
        result={'protocolVersion':'2025-11-25','capabilities':{},'serverInfo':{'name':'test','version':'1'}}
    else:
        args=msg['params']['arguments']
        mode=args.get('mode')
        if mode=='hang':
            time.sleep(10)
        if mode=='exit':
            break
        if mode=='invalid':
            print('not json',flush=True)
            continue
        token=msg['params']['_meta']['progressToken']
        print(json.dumps({'jsonrpc':'2.0','method':'notifications/progress','params':{'progressToken':token,'message':'Rendering page','progress':1}}),flush=True)
        result={'structuredContent':{'tool':msg['params']['name'],'arguments':args}}
        if mode=='error':
            result={'isError':True,'structuredContent':{'error':{'message':'private source text and API_KEY=secret-value'}}}
        if mode=='auth':
            result={'isError':True,'structuredContent':{'error':{'status':401,'message':'private source text'}}}
        if mode=='no_metadata':
            result={'content':[{'type':'text','text':'image saved'}]}
        if mode=='structured':
            result={'isError':args.get('is_error',True),'structuredContent':args['payload']}
        if mode=='rpc_error':
            print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'error':{'code':-32000,'message':'PRIVATE SOURCE','data':args['payload']}}),flush=True)
            continue
    print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':result}),flush=True)
''')
    monkeypatch.setenv("IMGHARNESS_MCP_COMMAND", shlex.join([sys.executable, str(script)]))
    return script


def test_stdio_handshake_repeated_calls_progress_and_process_cleanup(fake_mcp):
    progress = []
    assert connection_status()["configured"]
    with ImageMCPClient() as client:
        process = client.process
        arguments = {"images": ["/tmp/a file.png"], "prompt": "A calm scene."}
        result = client.call_tool("edit_image", arguments, on_progress=progress.append)
        assert result["tool"] == "edit_image" and result["arguments"]["images"] == ["/tmp/a file.png"]
        assert result["arguments"]["moderation"] == "low" and "moderation" not in arguments
        generated = client.call_tool("generate_image", {"prompt": "Second page"})["arguments"]
        assert generated["prompt"] == "Second page" and generated["moderation"] == "low"
        assert client.call_tool("generate_image", {"prompt": "Third page", "moderation": "auto"})["arguments"]["moderation"] == "auto"
        assert client.call_tool("list_image_models", {})["arguments"] == {}
        assert progress[0]["message"] == "Rendering page"
    assert process.poll() is not None


@pytest.mark.parametrize("mode,part", [("exit", "without a valid response"), ("invalid", "without a valid response"),
                                       ("error", "could not render"), ("auth", "credentials"),
                                       ("no_metadata", "no structured image metadata")])
def test_transport_and_provider_failures_do_not_echo_private_payloads(fake_mcp, mode, part):
    with ImageMCPClient() as client:
        with pytest.raises(MCPError, match=part) as exc:
            client.call_tool("generate_image", {"mode": mode})
    assert "private source" not in str(exc.value) and "secret-value" not in str(exc.value)


def test_timeout_cleans_up_blocked_server(fake_mcp):
    with ImageMCPClient() as client:
        process = client.process
        with pytest.raises(MCPError, match="timed out"):
            client.call_tool("generate_image", {"mode": "hang"}, timeout=.05)
    assert process.poll() is not None


def test_unknown_tools_never_reach_server(fake_mcp):
    with ImageMCPClient() as client:
        with pytest.raises(MCPError, match="not supported"):
            client.call_tool("run_shell", {})


@pytest.mark.parametrize("details,part,fatal", [
    ({"status": 400, "code": "invalid_value", "param": "size"}, "'size' setting", False),
    ({"status": 400, "code": "unsupported_parameter", "param": "background"}, "does not support the 'background'", False),
    ({"status": 401, "code": "invalid_api_key"}, "credentials", True),
    ({"status": 403, "code": "insufficient_permissions"}, "denied access", True),
    ({"status": 429, "code": "insufficient_quota"}, "image quota", True),
    ({"status": 429, "code": "rate_limit_exceeded"}, "rate or usage limit", True),
    ({"status": 404, "code": "model_not_found", "param": "model"}, "model or API endpoint was not found", False),
    ({"status": 500, "code": "internal_server_error"}, "service is unavailable", False),
])
def test_structured_provider_diagnostics_survive_stdio_without_private_messages(fake_mcp, details, part, fatal):
    details = dict(details, request_id="req_test123456")
    row = dict(details, error="PRIVATE PROMPT AND API_KEY=secret-value", message="PRIVATE PROVIDER MESSAGE", hint="PRIVATE HINT")
    with ImageMCPClient() as client:
        with pytest.raises(MCPError, match=part) as raised:
            client.call_tool("edit_image", {"mode": "structured", "payload": {"errors": [row]}})
    error = raised.value
    assert error.diagnostic == details
    assert error.fatal is fatal
    assert "HTTP " + str(details["status"]) in str(error)
    assert "req_test123456" in str(error)
    assert "PRIVATE" not in str(error) and "secret-value" not in json.dumps(error.diagnostic)


@pytest.mark.parametrize("mode,is_error", [("structured", False), ("rpc_error", True)])
def test_diagnostics_unwrap_jsonrpc_data_and_errors_without_mcp_error_flag(fake_mcp, mode, is_error):
    details = {"status": 400, "code": "unsupported_parameter", "param": "images[2].image_url", "request_id": "req_nested123"}
    payload = {"data": {"reason": {"errors": [{"error": {**details, "message": "PRIVATE SOURCE"}}]}}}
    with ImageMCPClient() as client:
        with pytest.raises(MCPError, match="images\\[2\\].image_url") as raised:
            client.call_tool("edit_image", {"mode": mode, "is_error": is_error, "payload": {"errors": [payload]}})
    assert raised.value.diagnostic == details
    assert "PRIVATE" not in str(raised.value)


def test_malicious_metadata_and_prompt_numbers_are_never_used_as_status_or_display(fake_mcp, monkeypatch):
    monkeypatch.setenv("TEST_IMAGE_SECRET_TOKEN", "private-token-value")
    payload = {"error": {"status": "401 PRIVATE", "code": "PRIVATE PROMPT", "param": "background; PRIVATE",
                         "request_id": "private-token-value", "message": "Scene 401 has an archive. PRIVATE PROMPT API_KEY=secret-value"}}
    with ImageMCPClient() as client:
        with pytest.raises(MCPError, match="could not render") as raised:
            client.call_tool("edit_image", {"mode": "structured", "payload": payload})
    assert raised.value.diagnostic == {}
    assert not raised.value.fatal
    assert "PRIVATE" not in str(raised.value) and "secret-value" not in str(raised.value)


@pytest.mark.parametrize("legacy,part", [
    ("The image service credentials are invalid.", "credentials"),
    ("The image service usage or request limit was reached.", "rate or usage limit"),
    ("The requested image model or API endpoint was not found.", "not found"),
])
def test_legacy_canned_harness_errors_remain_actionable(fake_mcp, legacy, part):
    with ImageMCPClient() as client:
        with pytest.raises(MCPError, match=part):
            client.call_tool("edit_image", {"mode": "structured", "payload": {"errors": [{"error": legacy}]}})


def test_diagnostic_unwrapping_is_bounded_for_deep_or_cyclic_wrappers():
    from pipeline.image_mcp import _provider_failure
    value = {"error": {}}
    value["error"]["data"] = value
    assert _provider_failure(value).diagnostic == {}
    deep = {"status": 401}
    for _ in range(30):
        deep = {"error": deep}
    assert _provider_failure(deep).diagnostic == {}


def test_discovers_configured_connection_without_exposing_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("IMGHARNESS_MCP_COMMAND", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('[mcp_servers.imgharness]\ncommand=' + json.dumps(sys.executable) + '\n[mcp_servers.imgharness.env]\nAPI_KEY="private-key-value"\n')
    result = connection_status()
    assert result["configured"] and "private-key-value" not in json.dumps(result)


@pytest.mark.parametrize("content", ["", "invalid TOML", '[mcp_servers.imgharness]\ncommand="/not/an/executable"',
                                    '[mcp_servers.imgharness]\nenabled=false\ncommand="python"'])
def test_missing_disabled_or_invalid_configuration_is_actionable(tmp_path, monkeypatch, content):
    monkeypatch.delenv("IMGHARNESS_MCP_COMMAND", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(content)
    result = connection_status()
    assert not result["configured"]
    if "/not/an/executable" in content:
        assert "executable was not found" in result["message"]
