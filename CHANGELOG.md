# Changelog

All notable changes to OpenMythos-0ai are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
Versioning: [Semantic Versioning](https://semver.org/)

## [Unreleased]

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
