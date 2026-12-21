# Changelog

All notable changes to **ModelFit-MCP** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-21

### Added
- Package-level `__version__` constant exported from `modelfit`.
- `HF_TOKEN` environment variable fallback in `HFHardwareClient`.
- Optional `limit` parameter on the `search_compatible_models` MCP tool and schema.
- CORS preflight (`OPTIONS`) support in the local HTTP micro-API gateway.
- Comprehensive offline unit test suite for the MCP server (`tests/test_server.py`) covering all 9 tools, schemas, and the STDIO JSON-RPC 2.0 loop.
- Expanded local HTTP gateway tests for invalid JSON, missing fields, `/swap`, CORS preflight, and 404 routes.
- MIT `LICENSE`, `.env.example`, and `CHANGELOG.md`.
- Syntax check (`py_compile`) step in `.github/workflows/ci.yml`.

### Fixed
- Return HTTP `400` on invalid JSON payloads or invalid `Content-Length` headers in `local_api.py`.
- Return JSON-RPC `-32601` (Method not found) for unknown methods and ignore all `notifications/*` messages in `server.py`.
- Removed unused imports across `hardware.py`, `adapter.py`, `cli.py`, and `server.py`, and moved `contextlib` import to module top.

## [0.1.1] - 2026-09-25

### Added
- `setup.py` packaging support for reliable installation.
- Standardized MCP JSON-RPC 2.0 protocol handling with full tool input schemas.
- Live PyPI E2E verification workflow and report.

## [0.1.0] - 2026-09-24

### Added
- Initial release with hardware profiling (`hardware.py`), Hugging Face discovery & sizing (`hf_client.py`), swappable local model gateway (`adapter.py`), empirical benchmarking (`evaluator.py`), high-speed ensemble aggregator (`ensemble.py`), code scaffolding (`code_gen.py`), CLI (`cli.py`), HTTP micro-API (`local_api.py`), and STDIO MCP server (`server.py`).
- GitHub Pages documentation site (`docs/index.html`) and automated deployment workflow.
