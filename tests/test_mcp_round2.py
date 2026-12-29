"""Regression tests for MCP server robustness and local-only guardrails."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

APPROVAL = "I_APPROVE_LOCAL_ONLY_HTTP_GET"


def load_mcp():
    path = Path("mcp/openmythos_0ai_mcp.py")
    spec = importlib.util.spec_from_file_location("openmythos_mcp_round2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mcp():
    return load_mcp()


class _Handler(BaseHTTPRequestHandler):
    hits = []

    def log_message(self, *args):
        pass

    def _redirect(self, location):
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        _Handler.hits.append((self.server.server_address[0], self.path, self.command))
        if self.path == "/to-public":
            return self._redirect("http://example.com/")
        if self.path == "/to-other-loopback":
            return self._redirect(f"http://127.0.0.2:{_Handler.other_port}/landed")
        if self.path == "/to-local":
            return self._redirect("/page")
        body = (
            b"<html><head><title>Lab</title>"
            b"<link rel='stylesheet' href='/a.css'></head>"
            b"<body><a href='/docs'>d</a><a href='http://[::1'>bad</a></body></html>"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)


@pytest.fixture(scope="module")
def servers():
    s1 = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    s2 = ThreadingHTTPServer(("127.0.0.2", 0), _Handler)
    _Handler.other_port = s2.server_port
    for s in (s1, s2):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s1.server_port}"
    for s in (s1, s2):
        s.shutdown()
        s.server_close()


# --- URL validation robustness -------------------------------------------------


@pytest.mark.parametrize("url", ["http://[::1", "http://[bad"])
def test_malformed_urls_are_reported_not_raised(mcp, url):
    result = mcp.validate_local_url(url)
    assert result["ok"] is False
    assert "malformed" in result["reason"]


def test_validate_url_tool_handles_malformed_url(mcp):
    assert mcp.openmythos_validate_url("http://[::1")["ok"] is False


def test_ipv6_loopback_url_still_allowed(mcp):
    assert mcp.validate_local_url("http://[::1]:3000/")["ok"] is True


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "http://192.168.1.1",
        "file:///etc/passwd",
        "http://user:pw@127.0.0.1/",
        "http://127.0.0.1:99999/",
        "http://127.0.0.1/\r\nX: y",
    ],
)
def test_existing_url_blocks_still_hold(mcp, url):
    assert mcp.validate_local_url(url)["ok"] is False


# --- Redirect guardrails -------------------------------------------------------


def test_redirect_to_public_host_is_blocked(mcp, servers):
    result = mcp.openmythos_http_head(servers + "/to-public")
    assert result["ok"] is False
    assert result["blocked"] is True
    assert "redirect" in result["reason"]
    assert result["status"] == 302


def test_redirect_to_public_host_blocked_for_get(mcp, servers):
    result = mcp.openmythos_http_get_preview(servers + "/to-public", approval=APPROVAL)
    assert result["ok"] is False
    assert result["blocked"] is True


def test_redirect_within_loopback_is_followed(mcp, servers):
    _Handler.hits.clear()
    result = mcp.openmythos_http_get_preview(
        servers + "/to-other-loopback", approval=APPROVAL
    )
    assert result["ok"] is True
    assert result["final_url"].startswith("http://127.0.0.2:")
    assert any(h[0] == "127.0.0.2" and h[1] == "/landed" for h in _Handler.hits)


def test_same_origin_redirect_is_followed(mcp, servers):
    result = mcp.openmythos_http_head(servers + "/to-local")
    assert result["ok"] is True
    assert result["final_url"].endswith("/page")


def test_probes_ignore_proxy_environment(mcp, servers, monkeypatch):
    # A proxy pointing at a closed port would break the request if it were used.
    for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    result = mcp.openmythos_http_head(servers + "/page")
    assert result["ok"] is True


# --- Redaction -----------------------------------------------------------------


def test_redacts_json_style_secrets(mcp):
    out = mcp.redact('{"api_key": "xyz123", "name": "ok"}')
    assert "xyz123" not in out
    assert '"name": "ok"' in out


def test_redacts_single_quoted_secrets(mcp):
    assert "abc" not in mcp.redact("{'secret': 'abc'}")


def test_redacts_bare_bearer_token(mcp):
    assert "abcdefghijkl" not in mcp.redact("sent Bearer abcdefghijkl today")


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer abcdef",
        "password: hunter2",
        "token=abc",
        "ghp_" + "a" * 30,
        "sk-" + "b" * 24,
    ],
)
def test_existing_redaction_still_works(mcp, text):
    out = mcp.redact(text)
    assert "[REDACTED]" in out
    for leak in ("abcdef", "hunter2", "abc", "a" * 30, "b" * 24):
        assert leak not in out or leak == "abc" and "token" not in text


def test_redaction_leaves_ordinary_text(mcp):
    assert mcp.redact("normal text: ok") == "normal text: ok"


def test_audit_event_redacts_payload(mcp, tmp_path, monkeypatch):
    log = tmp_path / "logs" / "audit.jsonl"
    monkeypatch.setattr(mcp, "AUDIT_LOG", log)
    mcp.audit_event("unit", {"nested": {"msg": "password: hunter2"}, "list": ["token=abc"]})
    event = json.loads(log.read_text().splitlines()[-1])
    dumped = json.dumps(event)
    assert "hunter2" not in dumped
    assert "token=abc" not in dumped


# --- Argument robustness -------------------------------------------------------


@pytest.mark.parametrize("ports", ["1-1024", "80", "22,80,443", "8000-8001,9000"])
def test_valid_port_specs(mcp, ports):
    plan = mcp.openmythos_lab_scan_plan("127.0.0.1", ports)
    assert plan["ok"] is True
    assert plan["would_run"] == ["nmap", "-sV", "-Pn", "-p", ports, "127.0.0.1"]


@pytest.mark.parametrize("ports", ["--script=x", "-oN", "80;id", "", "0", "70000", "10-5", "1-", "a"])
def test_invalid_port_specs_rejected_in_plan(mcp, ports):
    plan = mcp.openmythos_lab_scan_plan("127.0.0.1", ports)
    assert plan["ok"] is False
    assert plan["would_run"] is None
    assert plan["port_validation"]["ok"] is False


def test_active_scan_rejects_invalid_ports_before_running(mcp, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("nmap must not run")

    monkeypatch.setattr(mcp, "run_cmd", boom)
    result = mcp.openmythos_localhost_nmap_active(
        "127.0.0.1", "--script=x", approval="I_APPROVE_LOCAL_ONLY_SCAN"
    )
    assert result["ok"] is False
    assert result["blocked"] is True


def test_active_scan_still_blocks_public_targets(mcp, monkeypatch):
    monkeypatch.setattr(mcp, "run_cmd", lambda *a, **k: pytest.fail("must not run"))
    result = mcp.openmythos_localhost_nmap_active(
        "example.com", "80", approval="I_APPROVE_LOCAL_ONLY_SCAN"
    )
    assert result["blocked"] is True


def test_active_scan_still_requires_approval(mcp, monkeypatch):
    monkeypatch.setattr(mcp, "run_cmd", lambda *a, **k: pytest.fail("must not run"))
    result = mcp.openmythos_localhost_nmap_active("127.0.0.1", "80")
    assert result["blocked"] is True


def test_public_target_plan_still_blocked(mcp):
    plan = mcp.openmythos_lab_scan_plan("8.8.8.8", "80")
    assert plan["ok"] is False
    assert plan["would_run"] is None


def test_run_cmd_reports_missing_executable(mcp, monkeypatch):
    monkeypatch.setattr(mcp, "assert_repo_safe", lambda: None)
    result = mcp.run_cmd(["/nonexistent/openmythos-binary"])
    assert result["ok"] is False
    assert "could not execute" in result["error"]


def test_get_preview_invalid_max_bytes_does_not_raise(mcp, servers):
    result = mcp.openmythos_http_get_preview(
        servers + "/page", approval=APPROVAL, max_bytes="abc"
    )
    assert result["ok"] is True


def test_route_discovery_invalid_limits_do_not_raise(mcp, servers):
    result = mcp.openmythos_http_route_discovery(
        servers + "/page", approval=APPROVAL, max_bytes="abc", max_routes=None
    )
    assert result["ok"] is True
    paths = [r["path"] for r in result["same_origin_routes"]]
    assert "/a.css" in paths and "/docs" in paths
    assert any("malformed" in b["reason"] for b in result["blocked_references"])


def test_static_asset_inventory_invalid_max_assets(mcp, servers):
    result = mcp.openmythos_http_static_asset_inventory(
        servers + "/page", approval=APPROVAL, max_assets="many"
    )
    assert result["ok"] is True
    assert result["asset_count"] == 1


def test_header_diff_accepts_single_string_path(mcp, servers):
    result = mcp.openmythos_http_header_diff(servers, paths="/page")
    assert result["ok"] is True
    assert result["requested_path_count"] == 1
    assert result["responses"][0]["path"] == "/page"


def test_header_diff_malformed_path_is_blocked_not_raised(mcp, servers):
    result = mcp.openmythos_http_header_diff(servers, paths=["http://[::1", "/page"])
    assert result["blocked_path_count"] == 1
    assert result["response_count"] == 1


def test_header_diff_invalid_max_paths(mcp, servers):
    result = mcp.openmythos_http_header_diff(servers, max_paths="x")
    assert result["ok"] is True


def test_pytest_tool_invalid_maxfail(mcp, monkeypatch):
    seen = {}

    def fake(args, timeout=None):
        seen["args"] = args
        return {"ok": True}

    monkeypatch.setattr(mcp, "run_cmd", fake)
    mcp.openmythos_pytest(maxfail="x")
    assert "--maxfail=1" in seen["args"]


# --- Passive tools against a local server -------------------------------------


def test_fingerprint_reports_security_headers(mcp, servers):
    result = mcp.openmythos_http_fingerprint(servers + "/page", approval=APPROVAL)
    assert result["ok"] is True
    assert result["title"] == "Lab"
    assert "security_headers_present" in result["indicators"]


def test_security_headers_tool(mcp, servers):
    result = mcp.openmythos_http_security_headers(servers + "/page")
    assert result["ok"] is True
    statuses = {f["header"]: f["status"] for f in result["findings"]}
    assert statuses["x-frame-options"] == "present"
    assert statuses["content-security-policy"] == "missing"


def test_security_headers_blocks_public(mcp):
    assert mcp.openmythos_http_security_headers("http://example.com")["blocked"] is True


def test_robots_and_sitemap(mcp, servers):
    robots = mcp.openmythos_fetch_robots_txt(servers, approval=APPROVAL)
    assert robots["url"].endswith("/robots.txt")
    sitemap = mcp.openmythos_fetch_sitemap_xml(servers, approval=APPROVAL)
    assert sitemap["url"].endswith("/sitemap.xml")
    assert mcp.openmythos_fetch_robots_txt(servers)["blocked"] is True
    assert mcp.openmythos_fetch_sitemap_xml("http://example.com", approval=APPROVAL)["blocked"]


def test_generate_lab_report_writes_files(mcp, servers, tmp_path, monkeypatch):
    monkeypatch.setattr(mcp, "REPO", tmp_path)
    result = mcp.openmythos_generate_lab_report(servers + "/page", approval=APPROVAL)
    assert result["ok"] is True
    assert (tmp_path / result["json_report"]).exists()
    assert (tmp_path / result["markdown_report"]).exists()
    assert mcp.openmythos_generate_lab_report(servers + "/page")["blocked"] is True


def test_repo_info_and_policy(mcp):
    info = mcp.openmythos_repo_info()
    assert "markers" in info
    policy = mcp.openmythos_safety_policy()
    assert policy["public_target_scanning_enabled"] is False
    assert policy["shell_enabled"] is False


def test_nmap_dryrun_alias(mcp):
    assert mcp.openmythos_localhost_nmap_dryrun()["mode"] == "dry_run"


def test_timeout_parser(mcp):
    assert mcp._parse_timeout(None) == 90
    assert mcp._parse_timeout("5") == 5
    assert mcp._parse_timeout("-1") == 90
    assert mcp._parse_timeout("abc") == 90


def test_looks_like_static_asset(mcp):
    assert mcp._looks_like_static_asset("/x.CSS") is True
    assert mcp._looks_like_static_asset("/x.html") is False
