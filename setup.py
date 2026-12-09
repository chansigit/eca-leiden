# src/leiden.cpp is compiled once per CPU family, each into its own namespace (EL_NS); src/dispatch.cpp picks one at
# run time, so any x86-64 CPU runs it (the baseline build) and newer ones get their own. Every build: -O3, no
# -ffast-math, no FMA contraction (-ffp-contract=off) and integer weights: all give the same labels in the
# deterministic mode.
import os
import re
from concurrent.futures import ThreadPoolExecutor

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

VARIANTS = [
    ("k_sse2", ["-march=x86-64", "-mtune=generic"]),
    ("k_avx2", ["-march=x86-64-v3", "-mtune=generic"]),
    ("k_znver2", ["-march=znver2"]),
    ("k_avx512", ["-march=x86-64-v4", "-mtune=generic"]),
    ("k_skx", ["-march=skylake-avx512"]),
    ("k_znver4", ["-march=znver4"]),
]
COMMON = ["-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off", "-fno-math-errno", "-fvisibility=hidden",
          *os.environ.get("ECA_LEIDEN_CFLAGS", "-g0").split()]  # e.g. ECA_LEIDEN_CFLAGS=-g1 for perf annotate


class BuildExt(build_ext):
    objects = None  # the six builds of leiden.cpp, compiled once for both libraries

    def build_extension(self, ext):
        def one(variant):
            ns, march = variant
            return self.compiler.compile(["src/leiden.cpp"], output_dir=f"{self.build_temp}/{ns}",
                                         macros=[("EL_NS", ns)], include_dirs=["src"], extra_postargs=COMMON + march)

        if BuildExt.objects is None:
            with ThreadPoolExecutor(len(VARIANTS)) as pool:  # the six compiles at once
                BuildExt.objects = [o for objs in pool.map(one, VARIANTS) for o in objs]
        ext.extra_objects = BuildExt.objects
        super().build_extension(ext)

    def get_ext_filename(self, fullname):  # the C interface: a plain libeca_leiden.so
        *pkg, base = fullname.split(".")
        return os.path.join(*pkg, base + ".so") if base == "libeca_leiden" else super().get_ext_filename(fullname)


ext = Extension(
    "eca_leiden._core",
    sources=["eca_leiden/_core.pyx", "src/dispatch.cpp"],
    include_dirs=["src"],
    depends=["src/eca_leiden.hpp", "src/leiden.cpp"],
    language="c++",
    extra_compile_args=COMMON + ["-march=x86-64", "-mtune=generic"],
    extra_link_args=["-fopenmp"],
)

# libeca_leiden.so, the C interface (eca_leiden/eca_leiden.h): the same core without Python, libstdc++ and libgcc
# linked in and only eca_leiden_* exported (src/capi.map), so it mixes with any C++ runtime a process loads; its
# version is pyproject.toml's (tools/build-wheels.sh image adds the commit there)
VERSION = re.search(r'^version = "(.*)"', open("pyproject.toml").read(), re.M).group(1)
capi = Extension(
    "eca_leiden.libeca_leiden",
    sources=["src/capi.cpp", "src/dispatch.cpp"],
    include_dirs=["src"],
    depends=["src/eca_leiden.hpp", "src/leiden.cpp", "eca_leiden/eca_leiden.h", "src/capi.map"],
    define_macros=[("ECA_LEIDEN_VERSION", f'"{VERSION}"')],
    language="c++",
    extra_compile_args=COMMON + ["-march=x86-64", "-mtune=generic"],
    extra_link_args=["-fopenmp", "-static-libstdc++", "-static-libgcc", "-Wl,--version-script=src/capi.map"],
)

setup(ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}) + [capi],
      cmdclass={"build_ext": BuildExt})
