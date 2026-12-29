"""Deep enhancement round: model validation, generate robustness, doctor, CLI, MoDA, docs."""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import open_mythos
from open_mythos.cli import main
from open_mythos.diagnostics import collect_doctor_report, validate_endpoint_url
from open_mythos.main import MythosConfig, OpenMythos

ROOT = Path(__file__).resolve().parents[1]


def small_cfg(**overrides) -> MythosConfig:
    defaults = dict(
        vocab_size=100,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=64,
        max_loop_iters=2,
        prelude_layers=1,
        coda_layers=1,
        attn_type="gqa",
        n_experts=4,
        n_shared_experts=1,
        n_experts_per_tok=2,
        expert_dim=16,
        lora_rank=4,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
    )
    defaults.update(overrides)
    return MythosConfig(**defaults)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return OpenMythos(small_cfg()).eval()


IDS = torch.randint(0, 100, (2, 6), generator=torch.Generator().manual_seed(1))


# ---------------------------------------------------------------------------
# generate()
# ---------------------------------------------------------------------------


def test_generate_clamps_top_k_above_vocab(model):
    out = model.generate(IDS, max_new_tokens=3, top_k=1000)
    assert out.shape == (2, 9)
    assert int(out.max()) < 100


def test_generate_small_vocab_with_default_top_k():
    m = OpenMythos(small_cfg(vocab_size=10)).eval()
    out = m.generate(torch.randint(0, 10, (1, 4)), max_new_tokens=2)
    assert out.shape == (1, 6)


def test_generate_temperature_zero_is_greedy_and_deterministic(model):
    a = model.generate(IDS, max_new_tokens=4, temperature=0.0)
    b = model.generate(IDS, max_new_tokens=4, temperature=0.0)
    assert torch.equal(a, b)
    # Greedy choice equals argmax of the first-step logits.
    with torch.no_grad():
        logits = model(IDS)[:, -1, :]
    assert torch.equal(a[:, IDS.shape[1]], logits.argmax(dim=-1))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(temperature=-0.5), "temperature"),
        (dict(max_new_tokens=-1), "max_new_tokens"),
        (dict(n_loops=-1), "n_loops"),
        (dict(n_loops=0), "n_loops"),
    ],
)
def test_generate_rejects_invalid_arguments(model, kwargs, match):
    with pytest.raises(ValueError, match=match):
        model.generate(IDS, **{"max_new_tokens": 2, **kwargs})


@pytest.mark.parametrize("top_k", [0, -1, -100])
def test_generate_nonpositive_top_k_disables_filtering(model, top_k, monkeypatch):
    sampled = []
    original = torch.multinomial

    def record(probs, num_samples):
        sampled.append(probs.clone())
        return original(probs, num_samples=num_samples)

    monkeypatch.setattr(torch, "multinomial", record)
    with torch.no_grad():
        expected = torch.softmax(model(IDS, n_loops=8)[:, -1, :], dim=-1)
    out = model.generate(IDS, max_new_tokens=1, top_k=top_k)
    assert out.shape == (2, 7)
    assert torch.allclose(sampled[0], expected)


def test_generate_max_new_tokens_zero_returns_prompt(model):
    out = model.generate(IDS, max_new_tokens=0)
    assert torch.equal(out, IDS)


def test_generate_rejects_sequence_past_max_seq_len(model):
    with pytest.raises(ValueError, match="max_seq_len"):
        model.generate(torch.randint(0, 100, (1, 60)), max_new_tokens=10)


def test_generate_up_to_max_seq_len_is_allowed(model):
    out = model.generate(torch.randint(0, 100, (1, 60)), max_new_tokens=4)
    assert out.shape == (1, 64)


# ---------------------------------------------------------------------------
# forward() and configuration validation
# ---------------------------------------------------------------------------


def test_forward_rejects_non_2d_input(model):
    with pytest.raises(ValueError, match="2-D"):
        model(IDS[0])


def test_forward_rejects_empty_input(model):
    with pytest.raises(ValueError, match="non-empty"):
        model(torch.zeros(1, 0, dtype=torch.long))


def test_forward_rejects_too_long_input(model):
    with pytest.raises(ValueError, match="max_seq_len"):
        model(torch.randint(0, 100, (1, 65)))


@pytest.mark.parametrize("n_loops", [0, -1])
def test_forward_rejects_bad_n_loops(model, n_loops):
    with pytest.raises(ValueError, match="n_loops"):
        model(IDS, n_loops=n_loops)


@pytest.mark.parametrize("start_pos", [-1, 60])
def test_forward_rejects_bad_start_pos(model, start_pos):
    with pytest.raises(ValueError, match="max_seq_len"):
        model(IDS, start_pos=start_pos)


def test_forward_accepts_end_of_max_seq_len(model):
    with torch.no_grad():
        out = model(IDS[:, :1], start_pos=63)
    assert out.shape == (2, 1, 100)


def test_all_default_and_variant_configs_are_valid():
    from open_mythos import variants
    from open_mythos.main import _validate_config

    _validate_config(MythosConfig())
    for name in ("mythos_1b", "mythos_3b", "mythos_10b", "mythos_50b",
                 "mythos_100b", "mythos_500b", "mythos_1t"):
        _validate_config(getattr(variants, name)())


@pytest.mark.parametrize(
    "overrides",
    [
        dict(dim=32.0),
        dict(n_heads=True),
        dict(attn_type="mla", q_lora_rank=-1),
        dict(attn_type="mla", v_head_dim=0),
    ],
)
def test_more_invalid_config_values(overrides):
    with pytest.raises(ValueError):
        OpenMythos(small_cfg(**overrides))


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(attn_type="foo"), "attn_type"),
        (dict(dim=30), "divisible by n_heads"),
        (dict(n_heads=4, n_kv_heads=3), "divisible by n_kv_heads"),
        (dict(prelude_layers=-1), "prelude_layers"),
        (dict(coda_layers=-2), "coda_layers"),
        (dict(max_loop_iters=0), "max_loop_iters"),
        (dict(vocab_size=0), "vocab_size"),
        (dict(n_experts=0), "n_experts"),
        (dict(n_experts_per_tok=5), "n_experts_per_tok"),
        (dict(lora_rank=-1), "lora_rank"),
        (dict(dim=28, n_heads=4), "even"),
        (dict(attn_type="mla", qk_rope_head_dim=7), "qk_rope_head_dim"),
        (dict(attn_type="mla", kv_lora_rank=0), "kv_lora_rank"),
    ],
)
def test_invalid_config_raises_value_error(overrides, match):
    with pytest.raises(ValueError, match=match):
        OpenMythos(small_cfg(**overrides))


def test_valid_mla_config_still_builds():
    m = OpenMythos(small_cfg(attn_type="mla")).eval()
    assert m(IDS).shape == (2, 6, 100)


def test_mla_still_ignores_kv_head_divisibility():
    m = OpenMythos(small_cfg(attn_type="mla", n_heads=4, n_kv_heads=3)).eval()
    with torch.no_grad():
        assert m(IDS).shape == (2, 6, 100)


def test_zero_prelude_and_coda_layers_allowed():
    m = OpenMythos(small_cfg(prelude_layers=0, coda_layers=0)).eval()
    assert m(IDS).shape == (2, 6, 100)


# ---------------------------------------------------------------------------
# doctor / diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    ["http://[", "http://example.com:99999", "http://example.com:abc", "http://exa mple.com"],
)
def test_malformed_endpoint_is_reported_not_raised(url):
    result = validate_endpoint_url(url)
    assert result["configured"] is True
    assert result["valid"] is False
    assert result["error"]


def test_doctor_cli_malformed_endpoint_exits_1(monkeypatch, capsys):
    monkeypatch.setenv("OPENMYTHOS_ENDPOINT", "http://[")
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "malformed" in out


def test_doctor_text_invalid_timeout_not_nones(monkeypatch, capsys):
    monkeypatch.setenv("OPENMYTHOS_TIMEOUT", "abc")
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "Nones" not in out
    assert "timeout: invalid" in out


@pytest.mark.parametrize(
    "url",
    [
        "https://user:supersecret@[",
        "https://user:supersecret",
        "https://[supersecret]",
    ],
)
def test_doctor_report_does_not_leak_url_credentials(url):
    report = collect_doctor_report(endpoint_url=url)
    assert report["ok"] is False
    assert "supersecret" not in json.dumps(report)


# ---------------------------------------------------------------------------
# package exports
# ---------------------------------------------------------------------------


def test_star_import_only_lists_existing_names():
    for name in open_mythos.__all__:
        assert hasattr(open_mythos, name), name
    ns: dict = {}
    exec("from open_mythos import *", ns)
    assert "OpenMythos" in ns


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_smoke_small_vocab_succeeds(capsys):
    assert main(["smoke", "--vocab-size", "10", "--seed", "3"]) == 0
    assert "smoke test completed" in capsys.readouterr().out


@pytest.mark.parametrize("device", ["bogus", "meta", "", "mps"])
def test_smoke_rejects_bad_device_before_work(capsys, device):
    assert main(["smoke", "--device", device]) == 1
    captured = capsys.readouterr()
    assert "--device" in captured.err
    assert "selected model class" not in captured.out


def test_smoke_cpu_index_device_still_works():
    assert main(["smoke", "--device", "cpu:0", "--seed", "1"]) == 0


def test_smoke_gqa_odd_head_dim_clear_error(capsys):
    rc = main(["smoke", "--attn-type", "gqa", "--dim", "7", "--heads", "1", "--kv-heads", "1"])
    assert rc == 1
    assert "even" in capsys.readouterr().err


def test_smoke_seed_is_reproducible(capsys):
    main(["smoke", "--seed", "11"])
    first = capsys.readouterr().out
    main(["smoke", "--seed", "11"])
    second = capsys.readouterr().out
    pick = lambda text: [l for l in text.splitlines() if "generated token ids" in l]
    assert pick(first) and pick(first) == pick(second)


def test_smoke_seed_in_json_output(capsys):
    assert main(["smoke", "--seed", "5", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


@pytest.mark.parametrize("cmd", ["info", "doctor", "variants", "smoke"])
def test_empty_output_path_rejected(capsys, cmd):
    assert main([cmd, "--output", ""]) == 2
    assert "must not be empty" in capsys.readouterr().err


def test_missing_output_directory_fails_before_smoke_runs(tmp_path, capsys):
    target = tmp_path / "missing" / "report.txt"
    assert main(["smoke", "--output", str(target)]) == 2
    captured = capsys.readouterr()
    assert "does not exist" in captured.err
    assert "selected model class" not in captured.out
    assert not target.exists()


def test_output_parent_is_a_file(tmp_path, capsys):
    parent = tmp_path / "file.txt"
    parent.write_text("x", encoding="utf-8")
    assert main(["info", "--output", str(parent / "child.txt")]) == 2
    assert "not a directory" in capsys.readouterr().err


def test_output_file_is_utf8_without_bom(tmp_path):
    target = tmp_path / "variants.md"
    assert main(["variants", "--format", "markdown", "--output", str(target)]) == 0
    data = target.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")
    assert "mythos_1b" in data.decode("utf-8")


def test_smoke_cuda_unavailable_falls_back_to_cpu(monkeypatch, capsys):
    from open_mythos import cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cli._validate_device("cuda")
    assert cli._safe_device("cuda").type == "cpu"
    assert "falling back to CPU" in capsys.readouterr().out


def test_smoke_rejects_missing_cuda_index(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert main(["smoke", "--device", "cuda:3"]) == 1
    captured = capsys.readouterr()
    assert "CUDA device 3" in captured.err
    assert "selected model class" not in captured.out


@pytest.mark.parametrize("cmd", ["info", "doctor", "variants", "smoke"])
def test_whitespace_output_path_rejected(tmp_path, monkeypatch, capsys, cmd):
    monkeypatch.chdir(tmp_path)
    assert main([cmd, "--output", "   "]) == 2
    assert "must not be empty" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_info_into_missing_directory_exits_2(tmp_path, capsys):
    target = tmp_path / "missing" / "info.json"
    assert main(["info", "--json", "--output", str(target)]) == 2
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error, code, message",
    [
        (KeyboardInterrupt(), 130, "interrupted"),
        (MemoryError(), 1, "out of memory"),
        (torch.OutOfMemoryError("CUDA out of memory"), 1, "out of memory"),
        (RuntimeError(), 1, "RuntimeError"),
    ],
)
def test_cli_reports_interruption_and_memory_errors(monkeypatch, capsys, error, code, message):
    import argparse

    from open_mythos import cli

    def fail(args):
        raise error

    parser = cli.build_parser()
    monkeypatch.setattr(
        parser,
        "parse_args",
        lambda argv=None: argparse.Namespace(func=fail, output=None),
    )
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    assert main(["info"]) == code
    assert message in capsys.readouterr().err


def test_broken_pipe_exits_cleanly():
    with subprocess.Popen(
        [sys.executable, "-m", "open_mythos.cli", "info"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=ROOT,
    ) as proc:
        try:
            assert proc.stdout.read(5)
            proc.stdout.close()
            err = proc.stderr.read()
            proc.wait(timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert proc.returncode == 0
    assert b"BrokenPipeError" not in err
    assert b"Traceback" not in err


# ---------------------------------------------------------------------------
# documentation examples
# ---------------------------------------------------------------------------


def _python_blocks(path: Path):
    text = path.read_text(encoding="utf-8")
    return re.findall(r"^" + chr(96) * 3 + r"python\n(.*?)^" + chr(96) * 3, text, re.DOTALL | re.MULTILINE)


class _ShrinkExample(ast.NodeTransformer):
    """Reduce training batches, loop counts, and generated tokens in examples."""

    def visit_Call(self, node):
        self.generic_visit(node)
        for kw in node.keywords:
            if kw.arg in ("n_loops", "max_new_tokens") and isinstance(kw.value, ast.Constant):
                kw.value = ast.copy_location(ast.Constant(value=min(kw.value.value, 2)), kw.value)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "randint"
            and len(node.args) >= 3
            and isinstance(node.args[2], ast.Tuple)
        ):
            node.args[2] = ast.copy_location(ast.parse("(1, 8)", mode="eval").body, node.args[2])
        return node


def _run_lightweight_example(sources, monkeypatch):
    """Execute documented examples on a tiny CPU model, keeping their vocabulary."""
    import open_mythos.main as om

    built = []
    requested = []

    class TinyOpenMythos(OpenMythos):
        def __init__(self, cfg):
            # Validate the documented configuration without allocating its model.
            om._validate_config(cfg)
            requested.append(cfg)
            tiny = small_cfg(vocab_size=cfg.vocab_size, attn_type=cfg.attn_type)
            super().__init__(tiny)
            assert sum(p.numel() for p in self.parameters()) < 2_000_000
            built.append(self)

    monkeypatch.setattr(om, "OpenMythos", TinyOpenMythos)
    monkeypatch.setattr(open_mythos, "OpenMythos", TinyOpenMythos)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    ns = {"__name__": "__main__"}
    for source in sources:
        tree = _ShrinkExample().visit(ast.parse(source))
        code = compile(ast.fix_missing_locations(tree), "<documentation example>", "exec")
        exec(code, ns)
    assert built, "documentation example did not build a model"
    return ns


def test_readme_python_examples_run(monkeypatch):
    blocks = _python_blocks(ROOT / "README.md")
    assert any("mythos_1b()" in b for b in blocks)
    assert not any("mythos_7b" in b for b in blocks)
    assert len(blocks) >= 2
    for block in blocks:
        with monkeypatch.context() as mp:
            _run_lightweight_example([block], mp)


def test_api_doc_examples_run(monkeypatch):
    blocks = _python_blocks(ROOT / "docs" / "open_mythos.md")
    ran = 0
    previous = None
    for block in blocks:
        lines = [line for line in block.strip().splitlines() if line.strip()]
        is_program = lines and lines[0].startswith(("import ", "from ", "#"))
        if not is_program or "def " in block:
            continue
        if "import " in block:
            sources = [block]
            previous = block
        else:
            assert previous is not None
            sources = [previous, block]
        with monkeypatch.context() as mp:
            ns = _run_lightweight_example(sources, mp)
        if "logits_deep" in block:
            assert ns["logits_deep"].shape == (1, 8, 32000)
        if "max_new_tokens=128" in block:
            assert ns["output"].shape == (1, 7)
        ran += 1
    assert ran == 6
