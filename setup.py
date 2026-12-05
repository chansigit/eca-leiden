# src/leiden.cpp is compiled once per CPU family, each into its own namespace (EL_NS); src/dispatch.cpp picks one at
# run time, so any x86-64 CPU runs it (the baseline build) and newer ones get their own. Every build: -O3, no
# -ffast-math, no FMA contraction (-ffp-contract=off) and integer weights: all give the same labels in the
# deterministic mode.
import os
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
    def build_extension(self, ext):
        def one(variant):
            ns, march = variant
            return self.compiler.compile(["src/leiden.cpp"], output_dir=f"{self.build_temp}/{ns}",
                                         macros=[("EL_NS", ns)], include_dirs=["src"], extra_postargs=COMMON + march)

        with ThreadPoolExecutor(len(VARIANTS)) as pool:  # the six compiles at once
            ext.extra_objects = [o for objs in pool.map(one, VARIANTS) for o in objs]
        super().build_extension(ext)


ext = Extension(
    "eca_leiden._core",
    sources=["eca_leiden/_core.pyx", "src/dispatch.cpp"],
    include_dirs=["src"],
    depends=["src/eca_leiden.hpp", "src/leiden.cpp"],
    language="c++",
    extra_compile_args=COMMON + ["-march=x86-64", "-mtune=generic"],
    extra_link_args=["-fopenmp"],
)

setup(ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}), cmdclass={"build_ext": BuildExt})
