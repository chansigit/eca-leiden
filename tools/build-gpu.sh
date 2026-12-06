#!/bin/sh
# Build eca_leiden/libeca_leiden_gpu.so from src/gpu/leiden.cu. Needs nvcc (CUDA_HOME, default /usr/local/cuda) and a
# host compiler it accepts. The CUDA runtime is linked statically: the library needs only the NVIDIA driver.
#
# ECA_LEIDEN_CUDA_ARCH: compute capabilities to build machine code for, e.g. "80 89 90" (default: 70 75 80 86 89 90);
# PTX for the highest is always included, so newer GPUs compile it on first use.
set -e
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
cd "$(dirname "$0")/.."
ARCHS=${ECA_LEIDEN_CUDA_ARCH:-"70 75 80 86 89 90"}
GENCODE=""
for a in $ARCHS; do GENCODE="$GENCODE -gencode arch=compute_$a,code=sm_$a"; last=$a; done
GENCODE="$GENCODE -gencode arch=compute_$last,code=compute_$last"
"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 --fmad=false $GENCODE ${ECA_LEIDEN_NVCC_FLAGS:-} \
    -shared -cudart static -Xcompiler -fPIC,-fvisibility=hidden,-O3 \
    -o eca_leiden/libeca_leiden_gpu.so src/gpu/leiden.cu
echo "built eca_leiden/libeca_leiden_gpu.so: sm_$(echo $ARCHS | sed 's/ /, sm_/g'), PTX compute_$last"
