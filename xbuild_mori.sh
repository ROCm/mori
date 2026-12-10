#!/bin/bash
set -e

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"

# -DCMAKE_PREFIX_PATH=/usr/local/lib/python3.12/dist-packages/torch/share/cmake

#pip3 install --pre torch --index-url https://download.pytorch.org/whl/nightly/rocm7.1

full=${full:-0}

mkdir -p build
pushd build

if [[ ${full} -eq 1 ]]; then

#  apt-get install -y git ibverbs-utils libpci-dev libdw1 cython3 openmpi-bin libopenmpi-dev pybind11-dev libibverbs-dev libdrm-dev 

  rm -rf *
  DBG=0
  if [[ ${DBG} -eq 1 ]]; then
    CMAKE_BUILD_TYPE=RelWithDebInfo
    CMAKE_HIP_FLAGS="-gline-tables-only"
  else
    CMAKE_BUILD_TYPE=Release
    CMAKE_HIP_FLAGS=""
  fi
  export XLA_FFI_INCLUDE_DIR=/usr/local/lib/python3.12/dist-packages/jaxlib/include
  cmake -DUSE_ROCM=ON -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} \
      -DCMAKE_HIP_FLAGS=${CMAKE_HIP_FLAGS} -DBUILD_COLLECTIVE=ON \
      -DCMAKE_CXX_FLAGS="-DNDEBUG -Wno-deprecated-literal-operator" -DCMAKE_HIP_FLAGS="-DNDEBUG" \
      -DBUILD_EXAMPLES=ON -DWARP_ACCUM_UNROLL=1 -DUSE_BNXT=OFF \
      -DBUILD_APPLICATION=ON -DBUILD_SHMEM=ON -DBUILD_OPS=OFF -DBUILD_IO=OFF \
      -DBUILD_PYBINDS=OFF -DBUILD_UMBP=OFF -DBUILD_TESTS=ON -DENABLE_PROFILER=OFF \
      -DENABLE_DEBUG_PRINTF=OFF -DENABLE_STANDARD_MOE_ADAPT=OFF -DBUILD_OPS_DEVICE=OFF \
      -DBUILD_XLA_FFI_OPS=OFF -DWITH_MPI=ON -DMORI_MULTITHREAD_SUPPORT=ON \
      -DBUILD_TORCH_BOOTSTRAP=OFF -DBUILD_CCO=ON -DBUILD_CCO_SDMA=ON \
      -DROCM_PATH=/data/therock-10.2.0 \
      -DGPU_TARGETS=gfx950 ..  
fi


make -j 2>&1 | tee ../yyybuild.log

rm -f $SCRIPT_DIR/python/mori/*.so
find src -name "*.so" -exec cp {} $SCRIPT_DIR/python/mori \;

popd
