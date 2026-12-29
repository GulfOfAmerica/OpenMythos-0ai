"""Round 3: --version, variants listing, and --output overwrite protection."""
import json
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

import pytest

import open_mythos
from open_mythos.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_release_and_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert open_mythos.__version__ == "0.8.0"
    assert pyproject["tool"]["poetry"]["version"] == open_mythos.__version__


def test_cli_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == "openmythos 0.8.0"


def test_info_json_includes_version(capsys):
    assert main(["info", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "0.8.0"


def test_info_text_includes_version(capsys):
    assert main(["info"]) == 0
    assert "version: 0.8.0" in capsys.readouterr().out


def test_variants_text_lists_all_presets(capsys):
    assert main(["variants"]) == 0
    out = capsys.readouterr().out
    for name in ["mythos_1b", "mythos_3b", "mythos_10b", "mythos_50b", "mythos_100b", "mythos_500b", "mythos_1t"]:
        assert name in out
    assert "max_loop_iters" in out


def test_variants_json(capsys):
    assert main(["variants", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == "0.8.0"
    assert len(data["variants"]) == 7
    first = data["variants"][0]
    assert first["name"] == "mythos_1b"
    assert first["dim"] == 2048
    assert data["variants"][-1]["name"] == "mythos_1t"


def test_variants_markdown(capsys):
    assert main(["variants", "--format", "markdown"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# OpenMythos Model Variants")
    assert "| mythos_3b |" in out


@pytest.mark.parametrize("cmd", [["info", "--json"], ["doctor", "--json"], ["variants", "--json"]])
def test_output_refuses_overwrite_without_force(tmp_path, capsys, cmd):
    out = tmp_path / "report.json"
    out.write_text("keep me", encoding="utf-8")
    rc = main([*cmd, "--output", str(out)])
    assert rc == 2
    assert out.read_text(encoding="utf-8") == "keep me"
    assert "--force" in capsys.readouterr().err


def test_output_force_overwrites(tmp_path):
    out = tmp_path / "report.json"
    out.write_text("old", encoding="utf-8")
    assert main(["variants", "--json", "--output", str(out), "--force"]) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["variants"]) == 7


def test_output_new_file_without_force(tmp_path):
    out = tmp_path / "new.md"
    assert main(["info", "--format", "markdown", "--output", str(out)]) == 0
    assert "Version:" in out.read_text(encoding="utf-8")


def test_output_unwritable_path_clear_error(tmp_path, capsys):
    out = tmp_path / "missing" / "report.json"
    assert main(["info", "--json", "--output", str(out)]) == 2
    assert "cannot write output file" in capsys.readouterr().err
