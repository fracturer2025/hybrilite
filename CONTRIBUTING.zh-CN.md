# 参与贡献 HybriLite

**[English](CONTRIBUTING.md)** | **[简体中文](CONTRIBUTING.zh-CN.md)**

感谢你关注并希望参与 **HybriLite** 的开源建设！

## 工程原则

为了保证项目长期轻量、高速且易于维护，请遵循以下原则：
- **C99 零外部依赖**：`core/` 目录必须保持纯标准 ISO C99，不引入第三方 C/C++ 库。
- **遵循 Python Stable ABI**：`python/_core.c` 需严格兼容 `Py_LIMITED_API = 0x03090000`。
- **零警告编译**：所有 C 代码需在 `-Wall -Wextra -Werror` 下无警告通过。
- **测试先行**：新特性与 Bug 修复请附带对应的 C 或 `pytest` 单元测试。

## 本地开发环境

### 1. 运行纯 C99 核心测试
```bash
make test
# 在 Linux 环境下强烈建议同时运行内存安全检测：
make test-asan
```

### 2. 编译并运行 Python 测试与基准
```bash
pip install -e ".[dev]"
pytest
python benchmarks/bench.py
```

## 适合入门的贡献方向（Good First Issues）
- 更多平台 SIMD 优化（如 AVX-512、ARM NEON int8 内积优化）
- 扩展元数据过滤操作符（如 `$prefix`、`$contains`、`$exists`）
- 内置 MCP Server 封装，方便对接各类 AI 编程助手
- 更多语言示例、文档完善与真实场景评测集
