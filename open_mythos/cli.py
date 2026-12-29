from __future__ import annotations

import argparse
import contextlib
import os
import inspect
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

import open_mythos
import open_mythos.main as om
from open_mythos.diagnostics import (
    collect_doctor_report,
    render_doctor_markdown,
    render_doctor_text,
    render_smoke_markdown,
)


def _model_classes() -> list[tuple[str, type]]:
    classes: list[tuple[str, type]] = []
    for name in dir(om):
        obj = getattr(om, name)
        if inspect.isclass(obj) and "OpenMythos" in name:
            classes.append((name, obj))
    return classes


def _select_model_class(name: str | None = None) -> tuple[str, type]:
    classes = _model_classes()
    if not classes:
        raise RuntimeError("No OpenMythos model class found in open_mythos.main")

    if name:
        for cls_name, cls in classes:
            if cls_name == name:
                return cls_name, cls
        available = ", ".join(cls_name for cls_name, _ in classes)
        raise RuntimeError(f"Unknown model class {name!r}. Available: {available}")

    preferred = ["OpenMythos", "OpenMythosMLA", "OpenMythosGQA"]
    for preferred_name in preferred:
        for cls_name, cls in classes:
            if cls_name == preferred_name:
                return cls_name, cls

    return classes[0]


_SMOKE_DEVICE_TYPES = ("cpu", "cuda")


def _validate_device(requested: str) -> None:
    """Reject device strings the smoke test cannot run on, with a clear message."""
    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"--device {requested!r} is not a valid device (use cpu or cuda[:N])"
        ) from exc
    if device.type not in _SMOKE_DEVICE_TYPES:
        raise ValueError(
            f"--device {requested!r} is not supported by the smoke test (use cpu or cuda[:N])"
        )
    if device.type == "cuda" and device.index is not None and torch.cuda.is_available():
        count = torch.cuda.device_count()
        if device.index >= count:
            raise ValueError(
                f"--device {requested!r} refers to CUDA device {device.index}, "
                f"but only {count} CUDA device(s) are available"
            )


def _safe_device(requested: str, quiet: bool = False) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if not quiet:
            print(
                "[!] CUDA requested but no CUDA GPU/runtime is available; falling back to CPU"
            )
        return torch.device("cpu")
    return torch.device(requested)


def _filtered_kwargs(callable_obj: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(callable_obj)
    return {
        key: value
        for key, value in candidates.items()
        if key in sig.parameters
    }


def _build_config(args: argparse.Namespace, quiet: bool = False) -> Any:
    if not hasattr(om, "MythosConfig"):
        raise RuntimeError("OpenMythos requires cfg, but MythosConfig was not found")

    cfg_cls = om.MythosConfig

    candidates: dict[str, Any] = {
        "vocab_size": args.vocab_size,
        "dim": args.dim,
        "d_model": args.dim,
        "hidden_dim": args.hidden_dim,
        "intermediate_size": args.hidden_dim,
        "n_layers": args.layers,
        "num_layers": args.layers,
        "n_heads": args.heads,
        "num_heads": args.heads,
        "n_kv_heads": args.kv_heads,
        "num_kv_heads": args.kv_heads,
        "max_seq_len": args.max_seq_len,
        "max_position_embeddings": args.max_seq_len,
        "dropout": 0.0,
        "attn_type": args.attn_type,
    }

    kwargs = _filtered_kwargs(cfg_cls, candidates)

    if not quiet:
        print(f"[+] config class: MythosConfig{inspect.signature(cfg_cls)}")
        print(f"[+] config kwargs: {kwargs}")

    return cfg_cls(**kwargs)


def _build_model(cls: type, args: argparse.Namespace, quiet: bool = False) -> Any:
    sig = inspect.signature(cls)

    if "cfg" in sig.parameters:
        cfg = _build_config(args, quiet=quiet)
        return cls(cfg)

    if "config" in sig.parameters:
        cfg = _build_config(args, quiet=quiet)
        return cls(config=cfg)

    candidates: dict[str, Any] = {
        "vocab_size": args.vocab_size,
        "dim": args.dim,
        "d_model": args.dim,
        "hidden_dim": args.hidden_dim,
        "intermediate_size": args.hidden_dim,
        "n_layers": args.layers,
        "num_layers": args.layers,
        "n_heads": args.heads,
        "num_heads": args.heads,
        "n_kv_heads": args.kv_heads,
        "num_kv_heads": args.kv_heads,
        "max_seq_len": args.max_seq_len,
        "max_position_embeddings": args.max_seq_len,
        "dropout": 0.0,
        "attn_type": args.attn_type,
    }

    kwargs = _filtered_kwargs(cls, candidates)
    if not quiet:
        print(f"[+] model kwargs: {kwargs}")
    return cls(**kwargs)


def _resolve_format(args: argparse.Namespace) -> str:
    if getattr(args, "json_output", False):
        return "json"
    return getattr(args, "format", "text") or "text"


class OutputWriteError(Exception):
    """Raised when --output cannot be written safely."""


def _emit_output(
    text: str, output_path: str | None, force: bool = False
) -> None:
    if output_path is not None:
        if not output_path.strip():
            raise OutputWriteError("--output must not be empty; pass a file path")
        path = Path(output_path)
        if path.is_dir():
            raise OutputWriteError(
                f"output path {output_path} is a directory; pass a file path"
            )
        if path.exists() and not force:
            raise OutputWriteError(
                f"output file {output_path} already exists; pass --force to overwrite it"
            )
        try:
            path.write_text(text, encoding="utf-8")
        except OSError as exc:
            raise OutputWriteError(
                f"cannot write output file {output_path}: {exc.strerror or exc}"
            ) from exc
    else:
        print(text, end="")


def _check_output_target(args: argparse.Namespace) -> None:
    """Fail early (before any work) when --output points at a directory."""
    output_path = getattr(args, "output", None)
    if output_path is None:
        return
    if not output_path.strip():
        raise OutputWriteError("--output must not be empty; pass a file path")
    path = Path(output_path)
    if path.is_dir():
        raise OutputWriteError(
            f"output path {output_path} is a directory; pass a file path"
        )
    parent = path.parent
    if not parent.exists():
        raise OutputWriteError(
            f"cannot write output file {output_path}: directory {str(parent)} does not exist"
        )
    if not parent.is_dir():
        raise OutputWriteError(
            f"cannot write output file {output_path}: {str(parent)} is not a directory"
        )


def _capture_text(render) -> tuple[int, str]:
    """Run a text renderer, capturing what it prints to stdout."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = render()
    return rc, buffer.getvalue()


def _emit(args: argparse.Namespace, text: str) -> None:
    _emit_output(text, getattr(args, "output", None), bool(getattr(args, "force", False)))


def _package_version() -> str:
    return getattr(open_mythos, "__version__", "unknown")


def cmd_info(args: argparse.Namespace) -> int:
    classes = _model_classes()
    fmt = _resolve_format(args)
    payload: dict[str, Any] = {
        "version": _package_version(),
        "package_path": getattr(open_mythos, "__file__", "unknown"),
        "main_module": om.__file__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "has_mythos_config": hasattr(om, "MythosConfig"),
        "model_classes": [
            {"name": name, "signature": str(inspect.signature(cls))}
            for name, cls in classes
        ],
    }

    if fmt == "json":
        _emit(args, json.dumps(payload, indent=2) + "\n")
        return 0 if classes else 1

    if fmt == "markdown":
        lines = [
            "# OpenMythos Package Info",
            "",
            "- **Version:** " + chr(96) + str(payload["version"]) + chr(96),
            f"- **PyTorch:** `{payload['torch_version']}` (CUDA: `{payload['cuda_available']}`)",
            f"- **Model Classes ({len(classes)}):** "
            + (", ".join(f"`{c['name']}`" for c in payload["model_classes"]) or "none"),
        ]
        _emit(args, "\n".join(lines) + "\n")
        return 0 if classes else 1

    if getattr(args, "output", None):
        rc, text = _capture_text(lambda: _print_info_text(payload, classes))
        _emit(args, text)
        return rc
    return _print_info_text(payload, classes)


def _print_info_text(payload: dict[str, Any], classes: list[tuple[str, type]]) -> int:
    print("[+] open_mythos package loaded")
    print("[+] version: " + str(payload["version"]))
    print(f"[+] package path: {payload['package_path']}")
    print(f"[+] main module: {payload['main_module']}")
    print(f"[+] torch: {payload['torch_version']}")
    print(f"[+] cuda available: {payload['cuda_available']}")

    if hasattr(om, "MythosConfig"):
        print(f"[+] config: MythosConfig{inspect.signature(om.MythosConfig)}")

    if not classes:
        print("[!] No OpenMythos model classes discovered")
        return 1

    print("[+] model classes:")
    for name, cls in classes:
        print(f"    {name}{inspect.signature(cls)}")

    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_doctor_report(endpoint_url=args.endpoint)
    fmt = _resolve_format(args)
    if fmt == "json":
        rendered = json.dumps(report, indent=2) + "\n"
    elif fmt == "markdown":
        rendered = render_doctor_markdown(report)
    else:
        rendered = render_doctor_text(report)
    _emit(args, rendered)
    return 0 if report["ok"] else 1


def _validate_smoke_args(args: argparse.Namespace) -> None:
    positive_fields = (
        "vocab_size",
        "dim",
        "hidden_dim",
        "layers",
        "heads",
        "kv_heads",
        "max_seq_len",
        "seq_len",
        "batch_size",
    )
    for field in positive_fields:
        val = getattr(args, field, None)
        if val is None or val <= 0:
            raise ValueError(
                f"--{field.replace('_', '-')} must be a positive integer (got {val})"
            )
    if args.max_new_tokens < 0:
        raise ValueError(f"--max-new-tokens must be >= 0 (got {args.max_new_tokens})")
    if args.seq_len > args.max_seq_len:
        raise ValueError(
            f"--seq-len ({args.seq_len}) must be <= --max-seq-len ({args.max_seq_len})"
        )
    if args.dim % args.heads != 0:
        raise ValueError(
            f"--dim ({args.dim}) must be divisible by --heads ({args.heads})"
        )
    if args.heads % args.kv_heads != 0:
        raise ValueError(
            f"--heads ({args.heads}) must be divisible by --kv-heads ({args.kv_heads})"
        )
    _validate_device(args.device)
    if args.attn_type == "gqa" and (args.dim // args.heads) % 2 != 0:
        raise ValueError(
            f"--dim // --heads ({args.dim // args.heads}) must be even for GQA RoPE"
        )


def cmd_smoke(args: argparse.Namespace) -> int:
    _validate_smoke_args(args)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    fmt = _resolve_format(args)
    if fmt == "text" and getattr(args, "output", None):
        _check_output_target(args)
        rc, text = _capture_text(lambda: _run_smoke(args))
        _emit(args, text)
        return rc
    return _run_smoke(args)


def _run_smoke(args: argparse.Namespace) -> int:
    fmt = _resolve_format(args)
    structured = fmt in ("json", "markdown")
    t0 = time.perf_counter()

    device = _safe_device(args.device, quiet=structured)
    cls_name, cls = _select_model_class(args.model_class)

    if not structured:
        print(f"[+] selected model class: {cls_name}")
        print(f"[+] constructor: {cls_name}{inspect.signature(cls)}")
        print(f"[+] device: {device}")

    model = _build_model(cls, args, quiet=structured).to(device)
    model.eval()

    x = torch.randint(
        low=0,
        high=args.vocab_size,
        size=(args.batch_size, args.seq_len),
        dtype=torch.long,
        device=device,
    )

    if not structured:
        print(f"[+] input shape: {tuple(x.shape)}")

    with torch.no_grad():
        out = model(x)

    if isinstance(out, dict):
        primary = out.get("logits")
        if primary is None and out:
            primary = next(iter(out.values()))
    elif isinstance(out, (tuple, list)):
        primary = out[0]
    else:
        primary = out

    forward_shape = list(primary.shape) if hasattr(primary, "shape") else None
    generate_shape = None
    generated_tokens = None

    if not structured:
        print(f"[+] forward output type: {type(out).__name__}")
        if forward_shape is not None:
            print(f"[+] forward output shape: {tuple(forward_shape)}")

    if hasattr(model, "generate"):
        seed = x[:, : min(4, args.seq_len)]
        with torch.no_grad():
            try:
                generated = model.generate(seed, max_new_tokens=args.max_new_tokens)
            except TypeError:
                generated = model.generate(seed, args.max_new_tokens)

        generate_shape = list(generated.shape)
        generated_tokens = generated[0].detach().cpu().tolist()
        if not structured:
            print(f"[+] generate output shape: {tuple(generate_shape)}")
            print(f"[+] generated token ids[0]: {generated_tokens}")
    elif not structured:
        print("[!] model has no generate() method; forward smoke test passed")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if structured:
        result = {
            "ok": True,
            "model_class": cls_name,
            "device": str(device),
            "attn_type": args.attn_type,
            "input_shape": list(x.shape),
            "forward_output_type": type(out).__name__,
            "forward_output_shape": forward_shape,
            "generate_output_shape": generate_shape,
            "generated_token_count": len(generated_tokens) if generated_tokens is not None else 0,
            "elapsed_ms": elapsed_ms,
        }
        if fmt == "json":
            rendered = json.dumps(result, indent=2) + "\n"
        else:
            rendered = render_smoke_markdown(result)
        _emit(args, rendered)
        return 0

    print("[+] OpenMythos smoke test completed")
    return 0


def _add_export_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--format",
        choices=["text", "json", "markdown"],
        default="text",
        help="Output format (default: text)",
    )
    subparser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Shorthand for --format json",
    )
    subparser.add_argument(
        "--output",
        default=None,
        help="Optional file path to write formatted output",
    )
    subparser.add_argument(
        "--force",
        action="store_true",
        help="Allow --output to overwrite an existing file",
    )


_VARIANT_NAMES = (
    "mythos_1b",
    "mythos_3b",
    "mythos_10b",
    "mythos_50b",
    "mythos_100b",
    "mythos_500b",
    "mythos_1t",
)

_VARIANT_FIELDS = (
    "dim",
    "n_heads",
    "n_kv_heads",
    "max_seq_len",
    "max_loop_iters",
    "prelude_layers",
    "coda_layers",
    "attn_type",
    "n_experts",
    "n_experts_per_tok",
    "vocab_size",
)


def _collect_variants() -> list[dict[str, Any]]:
    from open_mythos import variants as variant_module

    rows: list[dict[str, Any]] = []
    for name in _VARIANT_NAMES:
        factory = getattr(variant_module, name, None)
        if factory is None:
            continue
        cfg = factory()
        row: dict[str, Any] = {"name": name}
        for field in _VARIANT_FIELDS:
            if hasattr(cfg, field):
                row[field] = getattr(cfg, field)
        rows.append(row)
    return rows


def cmd_variants(args: argparse.Namespace) -> int:
    """List the pre-configured model variants and their key hyperparameters."""
    rows = _collect_variants()
    wanted = getattr(args, "name", None)
    if wanted:
        rows = [row for row in rows if row["name"] == wanted]
        if not rows:
            raise ValueError(
                f"unknown variant {wanted!r}. Available: " + ", ".join(_VARIANT_NAMES)
            )
    fmt = _resolve_format(args)
    if fmt == "json":
        _emit(args, json.dumps({"version": _package_version(), "variants": rows}, indent=2) + "\n")
        return 0 if rows else 1
    columns = ["name", *[f for f in _VARIANT_FIELDS if rows and f in rows[0]]]
    if fmt == "markdown":
        lines = [
            "# OpenMythos Model Variants",
            "",
            "| " + " | ".join(columns) + " |",
            "|" + "|".join("---" for _ in columns) + "|",
        ]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
        _emit(args, "\n".join(lines) + "\n")
        return 0 if rows else 1
    if getattr(args, "output", None):
        rc, text = _capture_text(lambda: _print_variants_text(rows, columns))
        _emit(args, text)
        return rc
    return _print_variants_text(rows, columns)


def _print_variants_text(rows: list[dict[str, Any]], columns: list[str]) -> int:
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in columns} if rows else {}
    print("  ".join(c.ljust(widths[c]) for c in columns))
    for row in rows:
        print("  ".join(str(row.get(c, "")).ljust(widths[c]) for c in columns))
    return 0 if rows else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openmythos",
        description="OpenMythos local model runner",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="openmythos " + _package_version(),
    )

    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="Show package, torch, and model metadata")
    _add_export_args(p_info)
    p_info.set_defaults(func=cmd_info)

    p_doctor = sub.add_parser(
        "doctor",
        help="Validate configuration, endpoint URL, timeout env vars, API key presence, and runtime readiness",
    )
    p_doctor.add_argument(
        "--endpoint",
        default=None,
        help="Endpoint URL to validate (defaults to OPENMYTHOS_ENDPOINT)",
    )
    _add_export_args(p_doctor)
    p_doctor.set_defaults(func=cmd_doctor)

    p_variants = sub.add_parser(
        "variants", help="List pre-configured model variants (1B to 1T) and key hyperparameters"
    )
    p_variants.add_argument(
        "--name",
        default=None,
        choices=list(_VARIANT_NAMES),
        help="Show only one variant (for example mythos_10b)",
    )
    _add_export_args(p_variants)
    p_variants.set_defaults(func=cmd_variants)

    p_smoke = sub.add_parser("smoke", help="Run a small local forward/generate smoke test")
    p_smoke.add_argument("--model-class", default=None, help="Specific model class name")
    p_smoke.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0, etc.")
    p_smoke.add_argument("--vocab-size", type=int, default=512)
    p_smoke.add_argument("--dim", type=int, default=128)
    p_smoke.add_argument("--hidden-dim", type=int, default=256)
    p_smoke.add_argument("--layers", type=int, default=2)
    p_smoke.add_argument("--heads", type=int, default=4)
    p_smoke.add_argument("--kv-heads", type=int, default=2)
    p_smoke.add_argument("--max-seq-len", type=int, default=128)
    p_smoke.add_argument("--seq-len", type=int, default=16)
    p_smoke.add_argument("--batch-size", type=int, default=1)
    p_smoke.add_argument("--max-new-tokens", type=int, default=8)
    p_smoke.add_argument("--attn-type", default="mla", choices=["mla", "gqa"])
    p_smoke.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed the random number generator so the smoke run is reproducible",
    )
    _add_export_args(p_smoke)
    p_smoke.set_defaults(func=cmd_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "func"):
        args = parser.parse_args(["info"])

    try:
        _check_output_target(args)
        return args.func(args)
    except OutputWriteError as exc:
        print("[!] openmythos: " + str(exc), file=sys.stderr)
        return 2
    except BrokenPipeError:
        # Downstream closed the pipe (for example piping into head).
        # Point stdout at devnull so the interpreter does not report an error on exit.
        with contextlib.suppress(Exception):
            devnull = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull, sys.stdout.fileno())
            finally:
                os.close(devnull)
        return 0
    except KeyboardInterrupt:
        print("[!] openmythos: interrupted", file=sys.stderr)
        return 130
    except (MemoryError, getattr(torch, "OutOfMemoryError", MemoryError)):
        print(
            "[!] openmythos failed: out of memory; try smaller --dim, --vocab-size, or --batch-size",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        message = str(exc).strip() or type(exc).__name__
        print(f"[!] openmythos failed: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
