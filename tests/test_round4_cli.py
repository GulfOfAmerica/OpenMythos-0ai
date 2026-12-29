"""Round 4: text-format --output, directory --output errors, and variants --name.

No network access or gh authentication is required.
"""
import json

import pytest

from open_mythos.cli import main


def _stdout_of(capsys, argv):
    assert main(argv) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("cmd", [["info"], ["variants"]])
def test_text_output_written_to_file(tmp_path, capsys, cmd):
    expected = _stdout_of(capsys, cmd)
    out = tmp_path / "report.txt"
    assert main([*cmd, "--output", str(out)]) == 0
    assert capsys.readouterr().out == ""
    assert out.read_text(encoding="utf-8") == expected


def test_smoke_text_output_written_to_file(tmp_path, capsys):
    out = tmp_path / "smoke.txt"
    assert main(["smoke", "--output", str(out)]) == 0
    assert capsys.readouterr().out == ""
    text = out.read_text(encoding="utf-8")
    assert "selected model class" in text
    assert "OpenMythos smoke test completed" in text


@pytest.mark.parametrize("cmd", [
    ["info"],
    ["info", "--json"],
    ["variants"],
    ["variants", "--format", "markdown"],
    ["doctor"],
    ["smoke"],
    ["smoke", "--json"],
])
def test_directory_output_gives_clear_error(tmp_path, capsys, cmd):
    assert main([*cmd, "--output", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "is a directory" in err
    assert "--force" not in err


def test_directory_output_with_force_still_rejected(tmp_path, capsys):
    assert main(["info", "--json", "--output", str(tmp_path), "--force"]) == 2
    assert "is a directory" in capsys.readouterr().err
    assert tmp_path.is_dir()


def test_text_output_still_refuses_overwrite(tmp_path, capsys):
    out = tmp_path / "variants.txt"
    out.write_text("keep me", encoding="utf-8")
    assert main(["variants", "--output", str(out)]) == 2
    assert out.read_text(encoding="utf-8") == "keep me"
    assert "--force" in capsys.readouterr().err
    assert main(["variants", "--output", str(out), "--force"]) == 0
    assert "mythos_1b" in out.read_text(encoding="utf-8")


def test_variants_name_filters_text(capsys):
    assert main(["variants", "--name", "mythos_10b"]) == 0
    out = capsys.readouterr().out
    assert "mythos_10b" in out
    assert "mythos_1b " not in out
    assert "mythos_1t" not in out


def test_variants_name_filters_json(capsys):
    assert main(["variants", "--name", "mythos_3b", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in data["variants"]] == ["mythos_3b"]
    assert data["variants"][0]["dim"] == 3072


def test_variants_name_filters_markdown(capsys):
    assert main(["variants", "--name", "mythos_1t", "--format", "markdown"]) == 0
    out = capsys.readouterr().out
    assert "| mythos_1t |" in out
    assert "mythos_500b" not in out


def test_variants_unknown_name_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["variants", "--name", "mythos_2b"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
