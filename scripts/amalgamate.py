"""Generate stb-style single-header C99 distribution: single_include/hybrilite.h.

Usage in any C/C++ project:
    // In ONE .c file:
    #define HYBRILITE_IMPLEMENTATION
    #include "hybrilite.h"

    // In all other files:
    #include "hybrilite.h"
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "single_include" / "hybrilite.h"

SOURCES = [
    "core/src/hl_tokenizer.c",
    "core/src/hl_vector.c",
    "core/src/hl_bm25.c",
    "core/src/hl_filter.c",
    "core/src/hl_ivf.c",
    "core/src/hl_storage.c",
    "core/src/hl_engine.c",
]


def strip_local_includes(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if re.match(r'^\s*#\s*include\s+"(hybrilite|hl_internal)\.h"', line):
            continue
        if "_POSIX_C_SOURCE" in line:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def build() -> Path:
    pub_h = (ROOT / "core/include/hybrilite.h").read_text(encoding="utf-8").strip()
    int_h = strip_local_includes((ROOT / "core/src/hl_internal.h").read_text(encoding="utf-8"))

    parts = [
        "/*",
        " * HybriLite v0.3.0 — Single-Header C99 Hybrid Search Engine",
        " * https://github.com/fracturer2025/hybrilite | MIT License",
        " *",
        " * Usage:",
        " *   In exactly ONE C/C++ source file, define HYBRILITE_IMPLEMENTATION",
        " *   before including this header:",
        " *",
        " *     #define HYBRILITE_IMPLEMENTATION",
        ' *     #include "hybrilite.h"',
        " *",
        " *   Link with -lm on Unix/Linux.",
        " */",
        "",
        "#if defined(HYBRILITE_IMPLEMENTATION) && !defined(_WIN32) && !defined(_POSIX_C_SOURCE)",
        "#define _POSIX_C_SOURCE 200809L",
        "#endif",
        "",
        pub_h,
        "",
        "#ifdef HYBRILITE_IMPLEMENTATION",
        "#ifndef HYBRILITE_IMPLEMENTATION_DONE",
        "#define HYBRILITE_IMPLEMENTATION_DONE",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        "/* ===== Internal Header (hl_internal.h) ===== */",
        int_h,
        "",
    ]

    for rel in SOURCES:
        src = strip_local_includes((ROOT / rel).read_text(encoding="utf-8"))
        parts.append(f"/* ===== {rel} ===== */")
        parts.append(src)
        parts.append("")

    parts.extend(
        [
            "#ifdef __cplusplus",
            "}",
            "#endif",
            "",
            "#endif /* HYBRILITE_IMPLEMENTATION_DONE */",
            "#endif /* HYBRILITE_IMPLEMENTATION */",
            "",
        ]
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"Generated single-header C99 library: {out} ({out.stat().st_size:,} bytes)")
