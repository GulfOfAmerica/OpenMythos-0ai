"""Diagnostics and structured report rendering for OpenMythos."""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

CORE_MODULES = ("torch", "transformers", "datasets")
OPTIONAL_MODULES = ("fastmcp", "flash_attn")
API_KEY_ENV_VARS = ("OPENMYTHOS_API_KEY", "HF_TOKEN", "OPENAI_API_KEY")


def _module_available(name: str) -> bool:
    """Return True if a Python module can be located."""
    return importlib.util.find_spec(name) is not None


def validate_endpoint_url(raw_url: str | None) -> dict[str, Any]:
    """Validate an HTTP(S) endpoint URL without leaking embedded credentials."""
    if raw_url is None or not str(raw_url).strip():
        return {
            "configured": False,
            "valid": True,
            "scheme": None,
            "host": None,
            "error": None,
        }

    text = str(raw_url).strip()
    try:
        parsed = urlparse(text)
        # Accessing .port validates it; urlparse raises ValueError for a
        # malformed IPv6 literal, a non-numeric port, or a port > 65535.
        _ = parsed.port
        hostname = parsed.hostname
    except ValueError:
        # Parser errors can quote parts of the URL, which may contain credentials.
        return {
            "configured": True,
            "valid": False,
            "scheme": None,
            "host": None,
            "error": "Endpoint URL is malformed; check the host and port (0-65535)",
        }
    if parsed.scheme not in ("http", "https"):
        return {
            "configured": True,
            "valid": False,
            "scheme": parsed.scheme or None,
            "host": parsed.hostname or None,
            "error": f"Endpoint URL must use http or https scheme (got {parsed.scheme!r})",
        }
    if not hostname:
        return {
            "configured": True,
            "valid": False,
            "scheme": parsed.scheme,
            "host": None,
            "error": "Endpoint URL is missing a valid hostname",
        }
    if any(ch.isspace() for ch in hostname):
        return {
            "configured": True,
            "valid": False,
            "scheme": parsed.scheme,
            "host": None,
            "error": "Endpoint URL hostname contains whitespace",
        }
    safe_host = hostname
    if parsed.port:
        safe_host = f"{safe_host}:{parsed.port}"
    return {
        "configured": True,
        "valid": True,
        "scheme": parsed.scheme,
        "host": safe_host,
        "error": None,
    }


def validate_timeout_env(raw_value: str | None, default: int = 90) -> dict[str, Any]:
    """Validate OPENMYTHOS_TIMEOUT environment variable."""
    if raw_value is None or not str(raw_value).strip():
        return {
            "configured": False,
            "valid": True,
            "value_seconds": default,
            "error": None,
        }
    try:
        parsed = int(str(raw_value).strip())
    except ValueError:
        return {
            "configured": True,
            "valid": False,
            "value_seconds": None,
            "error": f"OPENMYTHOS_TIMEOUT must be a positive integer (got {raw_value!r})",
        }
    if parsed <= 0:
        return {
            "configured": True,
            "valid": False,
            "value_seconds": parsed,
            "error": f"OPENMYTHOS_TIMEOUT must be > 0 (got {parsed})",
        }
    return {
        "configured": True,
        "valid": True,
        "value_seconds": parsed,
        "error": None,
    }


def collect_doctor_report(
    endpoint_url: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Collect configuration, dependency, and safety diagnostics for OpenMythos."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    raw_endpoint = (
        endpoint_url
        if endpoint_url is not None
        else os.environ.get("OPENMYTHOS_ENDPOINT")
    )
    endpoint = validate_endpoint_url(raw_endpoint)
    timeout = validate_timeout_env(os.environ.get("OPENMYTHOS_TIMEOUT"))

    api_keys = {
        var: bool(os.environ.get(var, "").strip())
        for var in API_KEY_ENV_VARS
    }

    core_deps = {mod: _module_available(mod) for mod in CORE_MODULES}
    optional_deps = {mod: _module_available(mod) for mod in OPTIONAL_MODULES}

    torch_version = None
    cuda_available = False
    if core_deps["torch"]:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())

    lock_path = root / "lab" / "policies" / "execution_lock.json"
    lock_present = lock_path.is_file()

    errors: list[str] = []
    warnings: list[str] = []

    if not endpoint["valid"] and endpoint["error"]:
        errors.append(endpoint["error"])
    if not timeout["valid"] and timeout["error"]:
        errors.append(timeout["error"])
    for mod, ok in core_deps.items():
        if not ok:
            errors.append(f"Missing required Python module: {mod}")
    if not any(api_keys.values()):
        warnings.append("No API keys configured (OPENMYTHOS_API_KEY / HF_TOKEN / OPENAI_API_KEY)")
    if not lock_present:
        warnings.append("Lab execution lock file not found at lab/policies/execution_lock.json")

    ok = len(errors) == 0
    return {
        "status": "ok" if ok else "error",
        "ok": ok,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "executable": Path(sys.executable).name,
            "torch_version": torch_version,
            "cuda_available": cuda_available,
        },
        "config": {
            "endpoint": endpoint,
            "timeout": timeout,
            "api_keys_configured": api_keys,
        },
        "dependencies": {
            "core": core_deps,
            "optional": optional_deps,
        },
        "lab_safety": {
            "execution_lock_present": lock_present,
        },
        "warnings": warnings,
        "errors": errors,
    }


def render_doctor_markdown(report: dict[str, Any]) -> str:
    """Render doctor diagnostics as structured Markdown."""
    rt = report["runtime"]
    cfg = report["config"]
    lines = [
        "# OpenMythos Doctor Report",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Timestamp:** `{report['timestamp']}`",
        f"- **Python:** `{rt['python_version']}` ({rt['platform']})",
        f"- **PyTorch:** `{rt['torch_version'] or 'not installed'}` (CUDA: `{rt['cuda_available']}`)",
        f"- **Timeout:** `{_format_timeout(cfg['timeout'])}` (valid: `{cfg['timeout']['valid']}`)",
        f"- **Endpoint:** `{cfg['endpoint']['host'] or 'not configured'}` (valid: `{cfg['endpoint']['valid']}`)",
        f"- **Execution Lock Present:** `{report['lab_safety']['execution_lock_present']}`",
        "",
        "## Dependencies",
        "",
        "| Module | Tier | Available |",
        "|--------|------|-----------|",
    ]
    for mod, avail in report["dependencies"]["core"].items():
        lines.append(f"| `{mod}` | core | {'yes' if avail else 'no'} |")
    for mod, avail in report["dependencies"]["optional"].items():
        lines.append(f"| `{mod}` | optional | {'yes' if avail else 'no'} |")

    lines.extend(["", "## API Keys (presence only)", ""])
    for var, is_set in cfg["api_keys_configured"].items():
        lines.append(f"- `{var}`: {'configured' if is_set else 'unset'}")

    if report["errors"]:
        lines.extend(["", "## Errors", ""])
        for err in report["errors"]:
            lines.append(f"- {err}")
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""])
        for warn in report["warnings"]:
            lines.append(f"- {warn}")

    return "\n".join(lines) + "\n"


def _format_timeout(timeout: dict[str, Any]) -> str:
    """Format the timeout for text output; invalid non-numeric values show as 'invalid'."""
    value = timeout["value_seconds"]
    return "invalid" if value is None else f"{value}s"


def render_doctor_text(report: dict[str, Any]) -> str:
    """Render concise plain-text doctor summary."""
    rt = report["runtime"]
    cfg = report["config"]
    lines = [
        f"[+] OpenMythos doctor: {report['status'].upper()}",
        f"[+] python: {rt['python_version']} ({rt['platform']})",
        f"[+] torch: {rt['torch_version'] or 'missing'} (cuda={rt['cuda_available']})",
        f"[+] timeout: {_format_timeout(cfg['timeout'])} (valid={cfg['timeout']['valid']})",
        f"[+] endpoint: {cfg['endpoint']['host'] or 'not configured'} (valid={cfg['endpoint']['valid']})",
        f"[+] execution lock: {'present' if report['lab_safety']['execution_lock_present'] else 'missing'}",
    ]
    for err in report["errors"]:
        lines.append(f"[!] ERROR: {err}")
    for warn in report["warnings"]:
        lines.append(f"[~] WARN: {warn}")
    return "\n".join(lines) + "\n"


def render_smoke_markdown(result: dict[str, Any]) -> str:
    """Render structured smoke-test evaluation output as Markdown."""
    lines = [
        "# OpenMythos Smoke Evaluation Report",
        "",
        f"- **Model Class:** `{result['model_class']}`",
        f"- **Device:** `{result['device']}`",
        f"- **Attention Type:** `{result['attn_type']}`",
        f"- **Input Shape:** `{result['input_shape']}`",
        f"- **Forward Output Type:** `{result['forward_output_type']}`",
        f"- **Forward Output Shape:** `{result['forward_output_shape']}`",
        f"- **Generate Output Shape:** `{result['generate_output_shape']}`",
        f"- **Elapsed (ms):** `{result['elapsed_ms']}`",
    ]
    return "\n".join(lines) + "\n"
