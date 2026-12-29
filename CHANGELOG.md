# Changelog

All notable changes to OpenMythos-0ai are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
Versioning: [Semantic Versioning](https://semver.org/)

## [Unreleased]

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
