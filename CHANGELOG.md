# Changelog

All notable changes to OpenMythos-0ai are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
Versioning: [Semantic Versioning](https://semver.org/)

## [Unreleased]

### Security
- MCP HTTP probes no longer follow redirects to hosts outside the local-only policy, and they ignore
  `http_proxy`/`https_proxy` environment variables so localhost probes cannot be routed through a proxy
- MCP audit log entries are redacted before they are written, and redaction now also catches JSON-style
  quoted secrets (for example `{"api_key": "..."}`) and bare `Bearer` credentials
- The active localhost nmap tool and the scan-plan tool reject port specifications that are not numeric
  ports or port ranges, so option-like values are never passed to nmap

### Added
- CI now also runs on Python 3.14
- `openmythos smoke --seed <n>` seeds the smoke test for reproducible runs
- Tests for the `open_mythos.moda` module, model and CLI validation, and lightweight documentation examples
- README **Development** and **Contributing** sections and instructions for installing this fork from source
- **CI runs on Python 3.10, 3.11, 3.12, and 3.13**, while keeping pip caching

### Fixed
- `requirements.txt` now pins `torch==2.11.0` and uses the same runtime and pytest constraints as `pyproject.toml`, so installing the package and the requirements in either order no longer downloads torch twice; the CPU Docker build and training requirements use the same torch pin
- README and CPU installation docs now recommend a single editable install in a virtual environment, explain how to reactivate it and what `requirements.txt` is for, and document optional flash-attn installation with `--no-build-isolation` and the automatic attention fallback
- `scripts/openmythos-run` and `lab/scripts/passive-audit` no longer fail when `.venv` is missing; they fall back to the system `python3`
- `scripts/openmythos-run` finds the repository from its own location (following symlinks) instead of assuming `~/OpenMythos-0ai`
- `scripts/build_openmythos_model.py` warns and uses the default of 4 threads when `OPENMYTHOS_THREADS` is not a positive integer instead of crashing
- The training script enables DataLoader `pin_memory` only when CUDA is available
- The training script now uses `torch.amp.GradScaler` for float16 training on CUDA, matching the README; the scaler is disabled for bfloat16 and on CPU
- Added tests for the script fixes, the build script, the dry-run local-only check, and the training flags

- Casting the model with `.to(torch.bfloat16)`, `.bfloat16()`, or `.half()` no longer turns the complex
  RoPE tables into real tensors, and ACT halting weights no longer promote bfloat16 or float16 activations to
  float32, so low-precision forward passes and `generate()` work for both GQA and MLA
- Multi-token continuation after a cached prefix (chunked decoding with a KV cache) no longer fails with an
  attention mask size mismatch; the causal mask is rectangular and chunked decoding matches a full forward pass
- MCP URL validation reports malformed URLs such as `http://[::1` as blocked instead of raising `ValueError`
- MCP tools no longer raise on non-numeric `max_bytes`, `max_routes`, `max_assets`, `max_paths`, or `maxfail`
  arguments; they fall back to the documented defaults
- `openmythos_http_header_diff` treats a single path passed as a string as one path instead of splitting it
  into characters, and reports malformed paths as blocked
- MCP route discovery skips malformed HTML references instead of failing
- The MCP command runner reports a missing executable instead of raising `OSError`
- MCP fingerprinting joins response headers with real newlines when searching for header indicators
- Test collection on Python 3.10 uses `tomli` because the standard-library `tomllib` module was added in Python 3.11
- `openmythos doctor` reports malformed endpoint URLs and invalid ports instead of raising an error; error
  messages do not repeat parts of the malformed URL. Text and Markdown reports show an invalid timeout as "invalid"
- `from open_mythos import *` no longer fails: the nonexistent `load_tokenizer` and `get_vocab_size`
  entries were removed from `__all__`
- CLI exits cleanly when its output pipe is closed, exits 130 when interrupted with Ctrl-C, and prints a helpful
  message when it runs out of memory (including PyTorch out-of-memory errors)
- README and API documentation examples now compute the spectral radius of the diagonal returned by `get_A()`,
  use the available `mythos_1b` variant, run on CPU when CUDA is unavailable, and include missing imports

### Behavior changes
- `scripts/build_openmythos_model.py` reports `"ok": false` when the forward smoke test fails (it already exited nonzero)
- `lab/scripts/evidence-bundle` and `lab/scripts/dryrun-evidence-report` no longer fall back to `sudo docker ps`; when docker is unavailable they record `docker unavailable` in `docker_state.txt`
- `lab/scripts/dryrun-evidence-report` rejects URLs that are not http/https localhost or loopback (127.0.0.0/8, `::1`) with exit code 3 before creating output or running `curl`

- MCP probes that are redirected to a non-local URL now return a blocked result (with the redirect status)
  instead of following the redirect
- MCP scan plans and active localhost scans with an invalid `ports` value now return `ok: false` and do not run
- `temperature=0` in `generate()` now performs greedy decoding (argmax) instead of dividing by zero
- `top_k` values above the vocabulary size are clamped to the vocabulary size. `top_k <= 0` (for example `0`
  or `-1`) still disables top-k filtering
- `n_loops=0` and negative loop counts are now rejected with `ValueError`. Previously `n_loops=0` fell back to
  `max_loop_iters`; `n_loops=None` still uses the default
- Invalid configurations, non-2-D or empty inputs, negative `start_pos`, and sequences or generation runs longer
  than `max_seq_len` now raise `ValueError` up front. Negative `temperature` and negative `max_new_tokens`
  are also rejected
- An empty or whitespace-only `--output` now exits 2 instead of printing to stdout
- `--output` paths whose parent directory is missing or is not a directory now exit 2 before the command does any work
- `smoke` rejects unsupported or invalid `--device` values before running; only CPU and CUDA devices are
  accepted, and unavailable generic CUDA still falls back to CPU
- `smoke --attn-type gqa` fails early with a clear error when the attention head dimension is odd

## [0.8.0] - 2026-12-28

### Added
- **`openmythos variants --name <variant>`** shows a single pre-configured variant (for example `mythos_10b`);
  works with `--json`, `--format markdown`, and `--output`. An unknown name is rejected by argparse (exit code 2)

### Fixed
- **`--output <file>` is now honored for text output** of `info`, `variants`, and `smoke`. Previously the text
  report was printed to stdout and no file was written (JSON and Markdown output already wrote the file)
- **`--output <dir>` reports that the path is a directory** (exit code 2) instead of the misleading
  "already exists; pass --force to overwrite it" message; the check runs before the command does any work

### Behavior changes
- **`info --output`, `variants --output`, and `smoke --output` in text format now write the report to the file**
  and print nothing to stdout, matching the JSON and Markdown formats
- **`--output` pointing at an existing directory now exits 2 with an "is a directory" error**, even with `--force`

### Changed
- **CI caches pip downloads** (`setup-python` `cache: pip` keyed on `requirements.txt` and `pyproject.toml`)

## [0.7.0] - 2026-12-28

### Added
- **`openmythos --version`** prints `openmythos 0.7.0`; `openmythos info` (text, JSON, and Markdown) now reports the package version
- **`open_mythos.__version__`** package attribute
- **`openmythos variants`** lists the pre-configured model variants (1B to 1T) with key hyperparameters; supports `--json`, `--format markdown`, and `--output`
- **`--force`** flag on `info`, `doctor`, `smoke`, and `variants` to allow `--output` to overwrite an existing file
- This changelog

### Changed
- **Package version aligned to the v0.7.0 release**: `pyproject.toml` was still `0.6.0`
- **`--output <file>` refuses to overwrite an existing file** (exit code 2, file left unchanged) unless `--force` is given;
  an unwritable output path now exits 2 with a clear message instead of a generic failure
