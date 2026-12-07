#!/bin/bash
# Release wheels of a commit, built with apptainer from a clean export (git archive):
#   OUT=<dir> bash tools/build-wheels.sh general|manylinux2014|image [commit]
# general  Linux x86-64 wheels for CPython 3.9 to 3.13, built in quay.io/pypa/manylinux_2_28_x86_64 (glibc 2.28 or
#          newer), version as in pyproject.toml: what `pip install` takes from a release.
# manylinux2014  the same for glibc 2.17 (CentOS 7), built in quay.io/pypa/manylinux2014_x86_64 with conda-forge's
#          GCC 14 for glibc 2.17 (the image's GCC 10 does not know znver4), libstdc++ and libgcc linked in statically
#          (the system's are too old) and their symbols kept inside (--exclude-libs,ALL: exported, the static
#          libstdc++'s STB_GNU_UNIQUE symbols mix with the system libstdc++ a module loaded later brings, free():
#          invalid pointer at scipy's import; found by the eca-umap session). The GPU part is built in that image by
#          that compiler too. Same labels and speed as general (docs/experiments.md 58); pip takes general where glibc
#          allows. Needs micromamba (MICROMAMBA=<path>) for the compiler.
# image    one CPython 3.12 wheel for ECA-RSI's compute image, built in python:3.12-trixie as eca-harmony's is; the
#          version gets the commit (0.2.0+g1234567) so the wheel names its source.
# auditwheel puts libgomp into each wheel. setup.py compiles the C++ core for all six CPU families whatever the build
# machine, so any x86-64 machine can build. The GPU part (eca_leiden/libeca_leiden_gpu.so, tools/build-gpu.sh) is
# built once, first, in the manylinux image by the CUDA 12 toolkit at CUDA_HOME on this machine (bound into the
# image), and goes into every wheel of the kind. Images: MANYLINUX_IMG, MANYLINUX2014_IMG and TRIXIE_IMG (.sif files;
# pulled when missing). The build dependencies come from PyPI. The export stays in $TMPDIR (printed).
set -euo pipefail
KIND=${1:?general, manylinux2014 or image}; REF=${2:-HEAD}
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:?OUT=<dir for the wheels>}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
CUDA_HOME=${CUDA_HOME:?CUDA_HOME=<a CUDA 12 toolkit> for the GPU part}
SHA=$(git -C "$SRC" rev-parse --verify "$REF^{commit}")
T=$(mktemp -d "${TMPDIR:-/tmp}/eca-leiden-wheels.XXXXXX"); echo "building $KIND wheels of $SHA in $T"
git -C "$SRC" archive --prefix=src/ "$SHA" | tar x -C "$T"
MIMG=${MANYLINUX_IMG:-$T/manylinux_2_28_x86_64.sif}; MREF=quay.io/pypa/manylinux_2_28_x86_64; NVF=""
if [ "$KIND" = manylinux2014 ]; then
  MIMG=${MANYLINUX2014_IMG:-$T/manylinux2014_x86_64.sif}; MREF=quay.io/pypa/manylinux2014_x86_64
  MAMBA_ROOT_PREFIX=$T/mamba "${MICROMAMBA:-micromamba}" create -y -q -p "$T/gcc" -c conda-forge --override-channels \
    "gxx_linux-64=14" "sysroot_linux-64=2.17" > "$T/gcc.log"
  CC=$T/gcc/bin/x86_64-conda-linux-gnu-gcc; CXX=$T/gcc/bin/x86_64-conda-linux-gnu-g++
  NVF="-ccbin $CXX -Xcompiler -static-libstdc++,-static-libgcc -Xlinker --exclude-libs,ALL -L$T/gcc/lib"
fi
[ -f "$MIMG" ] || apptainer pull "$MIMG" "docker://$MREF"
apptainer exec --cleanenv --bind "$T,$CUDA_HOME" --pwd "$T" --env "CUDA_HOME=$CUDA_HOME" \
  --env "ECA_LEIDEN_NVCC_FLAGS=$NVF" "$MIMG" sh src/tools/build-gpu.sh
case $KIND in
  general)
    IMG=$MIMG
    SCRIPT='gcc --version | head -1
      for py in cp39-cp39 cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
        /opt/python/$py/bin/python -m pip wheel -q --no-deps -w dist ./src
      done
      for w in dist/*.whl; do auditwheel repair -w "$OUT" "$w"; done' ;;
  manylinux2014)
    IMG=$MIMG
    SCRIPT="export CC=$CC CXX=$CXX LDFLAGS='-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL'
      export LDSHARED=\"\$CXX -pthread -shared\"; \$CXX --version | sed -n 1p
      for py in cp39-cp39 cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
        /opt/python/\$py/bin/python -m pip wheel -q --no-deps -w dist ./src
      done
      export LD_LIBRARY_PATH=$T/gcc/lib  # auditwheel bundles the compiler's libgomp (glibc 2.17)
      for w in dist/*.whl; do auditwheel repair --plat manylinux2014_x86_64 -w \"\$OUT\" \"\$w\"; done" ;;
  image)
    IMG=${TRIXIE_IMG:-$T/python312-trixie.sif}
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://python:3.12-trixie
    sed -i -E "s/^version = \"([^\"]+)\"/version = \"\1+g${SHA:0:7}\"/" "$T/src/pyproject.toml"
    SCRIPT='gcc --version | head -1
      python -m venv venv && venv/bin/pip install -q build auditwheel patchelf
      export PATH=$PWD/venv/bin:$PATH  # auditwheel runs patchelf from PATH
      python -m build --wheel --outdir dist ./src > build.log 2>&1 || { tail -40 build.log; exit 1; }
      auditwheel repair -w "$OUT" dist/*.whl' ;;
  *) echo "general, manylinux2014 or image" >&2; exit 2 ;;
esac
# --cleanenv: the host's compiler settings must not reach the image's compiler.
apptainer exec --cleanenv --bind "$T,$OUT" --pwd "$T" --env "OUT=$OUT" "$IMG" bash -euo pipefail -c "$SCRIPT"
ls -la "$OUT"; sha256sum "$OUT"/*.whl
