import os
import platform
import sys
from setuptools import Extension, setup

CORE_SOURCES = [
    "core/src/hl_tokenizer.c",
    "core/src/hl_vector.c",
    "core/src/hl_bm25.c",
    "core/src/hl_filter.c",
    "core/src/hl_ivf.c",
    "core/src/hl_storage.c",
    "core/src/hl_engine.c",
    "python/_core.c",
]

extra_compile_args = []
extra_link_args = []

is_windows = sys.platform == "win32"
machine = platform.machine().lower()

if is_windows and os.environ.get("HYBRILITE_CC", "").lower() != "gcc":
    # MSVC flags
    extra_compile_args.extend(["/O2", "/W3"])
    if os.environ.get("HYBRILITE_AVX2", "0") == "1":
        extra_compile_args.append("/arch:AVX2")
else:
    # GCC / Clang flags
    extra_compile_args.extend(["-O3", "-std=c99", "-Wall", "-Wextra"])
    if os.environ.get("HYBRILITE_NATIVE", "0") == "1":
        extra_compile_args.append("-march=native")
    elif os.environ.get("HYBRILITE_AVX2", "0") == "1" and machine in ("x86_64", "amd64"):
        extra_compile_args.extend(["-mavx2", "-mfma"])
    if not is_windows:
        extra_link_args.append("-lm")

ext_modules = [
    Extension(
        name="hybrilite._core",
        sources=CORE_SOURCES,
        include_dirs=["core/include", "core/src"],
        define_macros=[("Py_LIMITED_API", "0x03090000")],
        py_limited_api=True,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(
    ext_modules=ext_modules,
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
)
