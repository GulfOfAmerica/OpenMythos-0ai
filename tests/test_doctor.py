"""Tests for OpenMythos doctor diagnostics and structured JSON/Markdown CLI export."""

from __future__ import annotations

import json

from open_mythos.cli import main
from open_mythos.diagnostics import (
    collect_doctor_report,
    render_doctor_markdown,
    render_doctor_text,
    validate_endpoint_url,
    validate_timeout_env,
)


def test_validate_endpoint_url():
    assert validate_endpoint_url(None)["valid"] is True
    ok = validate_endpoint_url("https://api.example.com:8443/v1")
    assert ok["valid"] is True
    assert ok["scheme"] == "https"
    assert ok["host"] == "api.example.com:8443"

    # Never leaks userinfo/credentials in host summary
    with_creds = validate_endpoint_url("https://user:supersecret@api.example.com/v1")
    assert with_creds["valid"] is True
    assert "supersecret" not in json.dumps(with_creds)

    bad_scheme = validate_endpoint_url("ftp://example.com")
    assert bad_scheme["valid"] is False
    assert "http or https" in bad_scheme["error"]

    missing_host = validate_endpoint_url("http:///no-host")
    assert missing_host["valid"] is False


def test_validate_timeout_env():
    assert validate_timeout_env(None)["value_seconds"] == 90
    assert validate_timeout_env("120")["valid"] is True
    assert validate_timeout_env("0")["valid"] is False
    assert validate_timeout_env("-5")["valid"] is False
    assert validate_timeout_env("not-a-number")["valid"] is False


def test_collect_doctor_report_secret_safety(monkeypatch):
    secret = "sk-openmythos-secret-value-12345"
    monkeypatch.setenv("OPENMYTHOS_API_KEY", secret)
    monkeypatch.setenv("OPENMYTHOS_TIMEOUT", "60")
    monkeypatch.setenv("OPENMYTHOS_ENDPOINT", "http://127.0.0.1:8000")

    report = collect_doctor_report()
    assert report["ok"] is True
    assert report["status"] == "ok"
    assert report["config"]["api_keys_configured"]["OPENMYTHOS_API_KEY"] is True
    assert report["lab_safety"]["execution_lock_present"] is True
    assert secret not in json.dumps(report)

    md = render_doctor_markdown(report)
    assert "# OpenMythos Doctor Report" in md
    assert secret not in md

    txt = render_doctor_text(report)
    assert "OpenMythos doctor: OK" in txt
    assert secret not in txt


def test_cli_doctor_json_and_markdown_export(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("OPENMYTHOS_TIMEOUT", "45")
    monkeypatch.delenv("OPENMYTHOS_ENDPOINT", raising=False)

    assert main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["config"]["timeout"]["value_seconds"] == 45

    md_path = tmp_path / "doctor.md"
    assert main(["doctor", "--format", "markdown", "--output", str(md_path)]) == 0
    assert "# OpenMythos Doctor Report" in md_path.read_text(encoding="utf-8")


def test_cli_doctor_fails_on_invalid_endpoint_or_timeout(monkeypatch, capsys):
    monkeypatch.setenv("OPENMYTHOS_TIMEOUT", "-10")
    assert main(["doctor", "--endpoint", "ftp://bad.local", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert len(payload["errors"]) >= 2


def test_cli_info_and_smoke_structured_exports(capsys, tmp_path):
    assert main(["info", "--json"]) == 0
    info_data = json.loads(capsys.readouterr().out)
    assert "torch_version" in info_data
    assert len(info_data["model_classes"]) >= 1

    smoke_md = tmp_path / "smoke.md"
    rc = main([
        "smoke",
        "--vocab-size", "128",
        "--dim", "32",
        "--hidden-dim", "64",
        "--layers", "1",
        "--heads", "2",
        "--kv-heads", "2",
        "--max-seq-len", "32",
        "--seq-len", "8",
        "--max-new-tokens", "2",
        "--format", "markdown",
        "--output", str(smoke_md),
    ])
    assert rc == 0
    assert "# OpenMythos Smoke Evaluation Report" in smoke_md.read_text(encoding="utf-8")

    rc2 = main([
        "smoke",
        "--vocab-size", "128",
        "--dim", "32",
        "--hidden-dim", "64",
        "--layers", "1",
        "--heads", "2",
        "--kv-heads", "2",
        "--max-seq-len", "32",
        "--seq-len", "8",
        "--max-new-tokens", "2",
        "--json",
    ])
    assert rc2 == 0
    smoke_json = json.loads(capsys.readouterr().out)
    assert smoke_json["ok"] is True
    assert smoke_json["input_shape"] == [1, 8]
