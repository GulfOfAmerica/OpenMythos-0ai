"""Script robustness: venv fallback, repo-root resolution, build script, docker, local-only dry-run, training flags."""

import ast
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash") or "bash"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# openmythos-run / passive-audit
# ---------------------------------------------------------------------------


def test_openmythos_run_resolves_root_from_script_location(tmp_path):
    text = (ROOT / "scripts" / "openmythos-run").read_text()
    assert "$HOME/OpenMythos-0ai" not in text
    link = tmp_path / "run-link"
    link.symlink_to(ROOT / "scripts" / "openmythos-run")
    env = dict(os.environ, HOME=str(tmp_path / "no-such-home"))
    proc = subprocess.run(
        [BASH, str(link), "bogus-command"], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=60,
    )
    # Reaching the usage message means the cd to the repo root succeeded.
    assert proc.returncode == 1
    assert "Usage:" in proc.stdout


def test_openmythos_run_and_passive_audit_tolerate_missing_venv():
    for rel in ("scripts/openmythos-run", "lab/scripts/passive-audit"):
        text = (ROOT / rel).read_text()
        assert "if [ -f .venv/bin/activate ]; then" in text, rel
    run_text = (ROOT / "scripts" / "openmythos-run").read_text()
    assert "python3" in run_text


def test_passive_audit_without_venv_gets_past_activation():
    if (ROOT / ".venv").exists():
        pytest.skip("repo has a .venv")
    proc = subprocess.run(
        [BASH, str(ROOT / "lab" / "scripts" / "passive-audit")],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert "No such file" not in proc.stderr
    assert ".venv/bin/activate" not in proc.stderr


# ---------------------------------------------------------------------------
# build_openmythos_model.py
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def build_mod():
    return _load(ROOT / "scripts" / "build_openmythos_model.py", "build_openmythos_model")


@pytest.mark.parametrize(
    "raw,expected",
    [(None, 4), ("", 4), ("2", 2), (" 8 ", 8), ("abc", 4), ("1.5", 4), ("0", 4), ("-3", 4)],
)
def test_parse_threads(build_mod, raw, expected, capsys):
    assert build_mod.parse_threads(raw) == expected
    err = capsys.readouterr().err
    if raw in ("abc", "1.5", "0", "-3"):
        assert "WARNING" in err
    else:
        assert err == ""


def test_build_reports_failure_when_forward_smoke_fails(build_mod, monkeypatch, tmp_path, capsys):
    class BrokenModel:
        def __init__(self, cfg):
            pass

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter(())

        def state_dict(self):
            return {}

        def __call__(self, *args, **kwargs):
            raise RuntimeError("boom")

    class Cfg:
        vocab_size = 32
        max_seq_len = 16

    monkeypatch.setattr(build_mod, "load_symbols", lambda: ("fake", BrokenModel, Cfg))
    monkeypatch.setattr(build_mod, "make_config", lambda cls: Cfg())
    monkeypatch.setattr(build_mod, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(build_mod, "DEVICE", "cpu")
    rc = build_mod.main()
    out = capsys.readouterr()
    summary = json.loads(out.out)
    assert rc != 0
    assert summary["ok"] is False
    assert summary["forward_smoke_test"]["ok"] is False


def test_build_reports_ok_when_forward_smoke_passes(build_mod, monkeypatch, tmp_path, capsys):
    import torch

    class TinyModel(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.emb = torch.nn.Embedding(32, 4)
            self.head = torch.nn.Linear(4, 32)

        def forward(self, ids, n_loops=1):
            return self.head(self.emb(ids))

    class Cfg:
        vocab_size = 32
        max_seq_len = 16

    monkeypatch.setattr(build_mod, "load_symbols", lambda: ("fake", TinyModel, Cfg))
    monkeypatch.setattr(build_mod, "make_config", lambda cls: Cfg())
    monkeypatch.setattr(build_mod, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(build_mod, "DEVICE", "cpu")
    rc = build_mod.main()
    summary = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert summary["ok"] is True


# ---------------------------------------------------------------------------
# evidence scripts: no sudo docker fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel", ["lab/scripts/evidence-bundle", "lab/scripts/dryrun-evidence-report"])
def test_evidence_scripts_do_not_use_sudo_docker(rel):
    text = (ROOT / rel).read_text()
    assert "sudo docker" not in text
    assert "docker unavailable" in text


def test_docker_state_records_unavailable_without_sudo(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "docker").write_text("#!/bin/sh\nexit 1\n")
    (fake_bin / "sudo").write_text("#!/bin/sh\ntouch " + str(tmp_path / "sudo-called") + "\n")
    for f in fake_bin.iterdir():
        f.chmod(0o755)
    text = (ROOT / "lab" / "scripts" / "evidence-bundle").read_text()
    start = text.index('{\n  echo "# Docker State"')
    end = text.index("} > \"$OUT/docker_state.txt\"") + len("} > \"$OUT/docker_state.txt\"")
    snippet = "set -euo pipefail\nOUT=.\n" + text[start:end] + "\n"
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
    proc = subprocess.run([BASH, "-c", snippet], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "docker unavailable" in (tmp_path / "docker_state.txt").read_text()
    assert not (tmp_path / "sudo-called").exists()


# ---------------------------------------------------------------------------
# dryrun-evidence-report: local-only check before curl
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_curl(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "curl.log"
    (fake_bin / "curl").write_text(f"#!/bin/sh\necho \"$@\" >> {log}\nexit 7\n")
    (fake_bin / "curl").chmod(0o755)
    return fake_bin, log


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://8.8.8.8",
        "http://192.168.1.1:3000",
        "ftp://localhost",
        "http://user@localhost",
        "http://[::1",
        "http://localhost:abc",
        "http://127.0.0.999.1",
        "localhost:3000",
        "http://localhost.example.com",
        "file:///etc/passwd",
    ],
)
def test_dryrun_blocks_non_local_urls_before_curl(fake_curl, url):
    fake_bin, log = fake_curl
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
    proc = subprocess.run(
        [BASH, str(ROOT / "lab" / "scripts" / "dryrun-evidence-report"), url],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 3
    assert "Blocked" in proc.stderr
    assert not log.exists(), "curl must not run for blocked URLs"


@pytest.mark.parametrize("url", ["http://127.0.0.1:3000", "http://localhost:3000", "http://[::1]:3000", "http://127.0.0.2"])
def test_dryrun_allows_loopback_urls_to_preflight(fake_curl, url):
    fake_bin, log = fake_curl
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
    proc = subprocess.run(
        [BASH, str(ROOT / "lab" / "scripts" / "dryrun-evidence-report"), url],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert "Blocked" not in proc.stderr
    assert log.exists() and url in log.read_text()
    # Preflight fails because the fake curl exits 7.
    assert proc.returncode == 2


# ---------------------------------------------------------------------------
# training script
# ---------------------------------------------------------------------------


def _training_source():
    return (ROOT / "training" / "3b_fine_web_edu.py").read_text()


def test_training_pins_memory_only_with_cuda():
    src = _training_source()
    assert "pin_memory=True" not in src
    assert "pin_memory=torch.cuda.is_available()" in src


def test_training_uses_grad_scaler_for_fp16():
    src = _training_source()
    tree = ast.parse(src)
    assert tree is not None
    assert 'torch.amp.GradScaler("cuda", enabled=use_grad_scaler)' in src
    assert "scaler.scale(loss).backward()" in src
    assert "scaler.unscale_(optimizer)" in src
    assert "scaler.step(optimizer)" in src
    assert "use_grad_scaler = amp_dtype == torch.float16" in src
