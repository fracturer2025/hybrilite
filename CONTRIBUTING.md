# Contributing to HybriLite

**[English](CONTRIBUTING.md)** | **[简体中文](CONTRIBUTING.zh-CN.md)**

Thank you for your interest in contributing to **HybriLite**!

## Engineering Principles

HybriLite is intentionally designed to stay small, fast, and easy to maintain:
- **Zero external C dependencies**: Keep `core/` strictly standard ISO C99.
- **Python Stable ABI**: Keep `python/_core.c` compliant with `Py_LIMITED_API = 0x03090000`.
- **Clean builds**: All C code must compile cleanly with `-Wall -Wextra -Werror`.
- **Tests required**: Every bug fix or feature should include unit tests (C and/or Python).

## Local Development Setup

### 1. Run C99 Core Unit Tests
```bash
make test
# On Linux, also run AddressSanitizer + UBSan:
make test-asan
```

### 2. Build & Test Python Extension
```bash
pip install -e ".[dev]"
pytest
python benchmarks/bench.py
```

## Great First Contributions
- Additional SIMD optimizations (e.g., AVX-512, NEON int8 dot-product intrinsics)
- Additional metadata filter operators (`$contains`, `$prefix`, `$exists`)
- Built-in MCP Server wrapper for AI coding agents
- Documentation improvements & framework integration examples
