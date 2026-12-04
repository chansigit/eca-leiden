# One build for x86-64-v3 (AVX2). No -ffast-math and no FMA contraction (-ffp-contract=off): the result must not
# depend on the machine (src/leiden.cpp, header). Leiden waits on memory, not on arithmetic: per-CPU builds only if
# measured worthwhile (docs/experiments.md).
from Cython.Build import cythonize
from setuptools import Extension, setup

ext = Extension(
    "eca_leiden._core",
    sources=["eca_leiden/_core.pyx", "src/leiden.cpp"],
    include_dirs=["src"],
    depends=["src/eca_leiden.hpp"],
    language="c++",
    extra_compile_args=["-O3", "-std=c++17", "-fopenmp", "-march=x86-64-v3", "-mtune=generic", "-ffp-contract=off",
                        "-fno-math-errno", "-fvisibility=hidden", "-g0"],
    extra_link_args=["-fopenmp"],
)

setup(ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}))
