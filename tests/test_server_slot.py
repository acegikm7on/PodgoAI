"""One Windows logon process owns the MCP server."""

from mcp.server.transport_security import TransportSecurityMiddleware

from podgoai.mcp import claim_server_slot, http_security, mcp_url, release_server_slot


def test_clients_share_one_localhost_endpoint():
    assert mcp_url() == "http://127.0.0.1:8765/mcp"


def test_chatgpt_page_may_call_the_local_server():
    gate = TransportSecurityMiddleware(http_security())
    assert gate._validate_origin("https://chatgpt.com") is True
    assert gate._validate_origin("https://chat.openai.com") is True
    assert gate._validate_origin("https://evil.example") is False
    assert gate._validate_host("127.0.0.1:8765") is True


def test_a_second_process_does_not_take_the_slot(monkeypatch):
    import uuid
    # Exercise a real Windows mutex without competing with the live server.
    monkeypatch.setattr("podgoai.mcp._SLOT_NAME", "Local\\PodgoAI-test-" + uuid.uuid4().hex)
    assert claim_server_slot() is True
    try:
        assert claim_server_slot() is False
    finally:
        release_server_slot()
