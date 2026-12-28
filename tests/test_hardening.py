import importlib.util
import json
import subprocess
from pathlib import Path

from open_mythos import cli


def _load_mcp():
    path = Path("mcp/openmythos_0ai_mcp.py")
    spec = importlib.util.spec_from_file_location("openmythos_mcp_hardening", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_redact_handles_bearer_and_spaced_headers():
    mod = _load_mcp()
    sample = (
        "Authorization: Bearer super_secret_jwt_12345 "
        "Authorization: Basic dXNlcjpwYXNz "
        "api_key: my_api_secret_value "
        "token=abc123 "
        "ghp_abcdefghijklmnopqrstuvwxyz123456 "
        "sk-abcdefghijklmnopqrstuvwxyz123456"
    )
    redacted = mod.redact(sample)
    for leaked in (
        "super_secret_jwt_12345",
        "dXNlcjpwYXNz",
        "my_api_secret_value",
        "abc123",
        "ghp_abcdefghijklmnopqrstuvwxyz123456",
        "sk-abcdefghijklmnopqrstuvwxyz123456",
    ):
        assert leaked not in redacted
    assert "[REDACTED]" in redacted


def test_parse_timeout_handles_invalid_values():
    mod = _load_mcp()
    assert mod._parse_timeout("45") == 45
    assert mod._parse_timeout("0") == 90
    assert mod._parse_timeout("-5") == 90
    assert mod._parse_timeout("not-a-number") == 90
    assert mod._parse_timeout(None) == 90


def test_validate_local_target_hardening():
    mod = _load_mcp()
    assert mod.validate_local_target("LOCALHOST")["ok"] is True
    assert mod.validate_local_target("127.0.0.42")["ok"] is True
    assert mod.validate_local_target("")["ok"] is False
    assert mod.validate_local_target("   ")["ok"] is False
    assert mod.validate_local_target("localhost\r\nX-Injected: 1")["ok"] is False
    assert mod.validate_local_target("127.0.0.1\x00")["ok"] is False


def test_validate_local_url_hardening():
    mod = _load_mcp()
    assert mod.validate_local_url("http://127.0.0.1:3000/health")["ok"] is True
    assert mod.validate_local_url("http://[::1]:8080/")["ok"] is True
    assert mod.validate_local_url("http://127.0.0.1:99999/")["ok"] is False
    assert mod.validate_local_url("http://127.0.0.1:abc/")["ok"] is False
    assert mod.validate_local_url("http://user:pass@127.0.0.1:3000/")["ok"] is False
    assert mod.validate_local_url("http://127.0.0.1:3000/\r\nInjected: yes")["ok"] is False


def test_fuzz_dry_run_blocks_invalid_port_without_crashing():
    proc = subprocess.run(
        ["lab/scripts/fuzz-dry-run", "http://127.0.0.1:99999", "I_APPROVE_BOUNDED_LOCAL_ONLY_FUZZING"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["ok"] is False
    assert data["blocked"] is True
    assert data["executes_requests"] is False


def test_cli_smoke_rejects_invalid_args(capsys):
    assert cli.main(["smoke", "--seq-len", "0"]) == 1
    err = capsys.readouterr().err
    assert "--seq-len" in err

    assert cli.main(["smoke", "--seq-len", "256", "--max-seq-len", "64"]) == 1
    err = capsys.readouterr().err
    assert "--max-seq-len" in err

    assert cli.main(["smoke", "--dim", "130", "--heads", "4"]) == 1
    err = capsys.readouterr().err
    assert "divisible" in err
