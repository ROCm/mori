# Shmem examples contain device code (__global__ kernels) and must be compiled
# with hipcc. They define their own globalGpuStates. After ShmemInit, they call
# ShmemModuleInit on the loaded JIT module to get GpuStates initialized.

# Helper: create a shmem example (HIP compiled, links mori_shmem)
function(add_shmem_example name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS;INCLUDES" ${ARGN})
  add_executable(${name} ${ARG_SOURCES})
  set_source_files_properties(${ARG_SOURCES} PROPERTIES LANGUAGE HIP)
  target_link_libraries(${name} mori_shmem ${ARG_LIBS} hip::host hip::device)
  if(MORI_DEVICE_NIC_DEFINE)
    target_compile_definitions(${name} PRIVATE ${MORI_DEVICE_NIC_DEFINE})
  endif()
  if(ARG_INCLUDES)
    target_include_directories(${name} PRIVATE ${ARG_INCLUDES})
  endif()
endfunction()

# --- SDMA examples ---
add_executable(sdma_bw sdma/sdma_bw.cpp sdma/common.cpp sdma/utils.cpp
                       sdma/sdma_bw_kernel.cpp utils/args_parser.cpp)
target_include_directories(sdma_bw PRIVATE ${CMAKE_SOURCE_DIR}/examples/utils)
target_link_libraries(sdma_bw mori_application hip::host hip::device)

add_executable(
  sdma_bw_allgather sdma/sdma_bw_allgather.cpp sdma/common.cpp sdma/utils.cpp
                    sdma/sdma_bw_kernel.cpp utils/args_parser.cpp)
target_include_directories(sdma_bw_allgather
                           PRIVATE ${CMAKE_SOURCE_DIR}/examples/utils)
target_link_libraries(sdma_bw_allgather mori_application hip::host hip::device)

add_executable(sdma_rate sdma/sdma_rate.cpp sdma/common.cpp sdma/utils.cpp
                         sdma/sdma_rate_kernel.cpp utils/args_parser.cpp)
target_include_directories(sdma_rate PRIVATE ${CMAKE_SOURCE_DIR}/examples/utils)
target_link_libraries(sdma_rate mori_application hip::host hip::device)

add_executable(
  sdma_latency sdma/sdma_latency.cpp sdma/common.cpp sdma/utils.cpp
               sdma/sdma_latency_kernel.cpp utils/args_parser.cpp)
target_include_directories(sdma_latency
                           PRIVATE ${CMAKE_SOURCE_DIR}/examples/utils)
target_link_libraries(sdma_latency mori_application hip::host hip::device)

# Experimental probe: device-posted copies on odd SDMA engines. Contains device
# code, so it is compiled as HIP.
add_executable(sdma_odd_engine sdma/sdma_odd_engine.cpp)
set_source_files_properties(sdma/sdma_odd_engine.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(sdma_odd_engine mori_application hip::host hip::device)

# --- Dist RDMA examples ---
add_executable(dist_write dist_rdma_ops/dist_write.cpp utils/args_parser.cpp)
target_include_directories(dist_write
                           PRIVATE ${CMAKE_SOURCE_DIR}/examples/utils)
target_link_libraries(dist_write mori_application hip::host hip::device)

# --- Local RDMA examples ---
add_executable(send_recv_gpu local_rdma_ops/send_recv_gpu.cpp)
target_link_libraries(send_recv_gpu mori_application hip::host hip::device)

add_executable(write_gpu local_rdma_ops/write_gpu.cpp)
target_link_libraries(write_gpu mori_application hip::host hip::device)

add_executable(write_inline_gpu local_rdma_ops/write_inline_gpu.cpp)
target_link_libraries(write_inline_gpu mori_application hip::host hip::device)

add_executable(atomic_gpu local_rdma_ops/atomic_gpu.cpp)
target_link_libraries(atomic_gpu mori_application hip::host hip::device)

# --- Shmem examples (HIP compiled, contain device kernels) ---
add_shmem_example(put_thread_allgather SOURCES shmem/put_thread_allgather.cpp)
add_shmem_example(concurrent_put_thread SOURCES shmem/concurrent_put_thread.cpp)
add_shmem_example(concurrent_get_thread SOURCES shmem/concurrent_get_thread.cpp)
add_shmem_example(test_put_schar_nbi_thread SOURCES
                  shmem/test_put_schar_nbi_thread.cpp)
add_shmem_example(concurrent_put_imm_thread SOURCES
                  shmem/concurrent_put_imm_thread.cpp)
add_shmem_example(concurrent_put_signal_thread SOURCES
                  shmem/concurrent_put_signal_thread.cpp)
add_shmem_example(atomic_nonfetch_thread SOURCES
                  shmem/atomic_nonfetch_thread.cpp)
add_shmem_example(atomic_fetch_thread SOURCES shmem/atomic_fetch_thread.cpp)
add_shmem_example(test_p2p_direct_access SOURCES
                  shmem/test_p2p_direct_access.cpp)
add_shmem_example(sdma_put_test SOURCES shmem/sdma_put_test.cpp)

# --- Collective examples ---
add_executable(all_reduce collective/inter_node/oneshot_example.cpp)
target_link_libraries(all_reduce mori_collective hip::host hip::device)

add_executable(all2all collective/inter_node/oneshot_all2all.cpp)
target_link_libraries(all2all mori_collective hip::host hip::device)

add_executable(all_gather collective/inter_node/all_gather_example.cpp)
target_link_libraries(all_gather mori_shmem hip::host hip::device)

add_executable(allgather_sdma collective/sdma_allgather_example.cpp)
target_link_libraries(allgather_sdma mori_collective mori_shmem hip::host
                      hip::device)

add_executable(all2all_sdma collective/sdma_all2all_example.cpp)
target_link_libraries(all2all_sdma mori_collective mori_shmem hip::host
                      hip::device)

add_executable(allreduce_sdma collective/sdma_allreduce_example.cpp)
target_link_libraries(allreduce_sdma mori_collective mori_shmem hip::host
                      hip::device)

add_executable(allreduce_sdma_sync collective/sdma_allreduce_sync_example.cpp)
target_link_libraries(allreduce_sdma_sync mori_collective mori_shmem hip::host
                      hip::device)
add_executable(shmem_allreduce collective/shmem_allreduce_example.cpp)
target_link_libraries(shmem_allreduce mori_collective mori_shmem hip::host
                      hip::device)
add_executable(sdma_self_copy_test sdma/sdma_self_copy_test.cpp)
target_link_libraries(sdma_self_copy_test mori_collective mori_shmem hip::host
                      hip::device)

# Unified runtime-configurable benchmark for all XLA collectives (reduce_scatter,
# all_reduce, all_gather, all_to_all, collective_permute). Links the CCO-backed
# facade (no shmem dependency). Selects collective/dtype/op/mode/logS at runtime.
add_executable(collectives_benchmark collective/XLA/collectives_benchmark.cpp)
# The facade header now sub-allocates via mori::application::HeapVAManager, which
# this TU references directly. libmori_cco.so absorbs mori_application_static with
# hidden visibility, so link the static archive here to resolve those symbols in
# the executable (mirrors how XLA's Bazel target compiles mori_application in).
target_link_libraries(collectives_benchmark mori_application_static mori_cco hip::host hip::device)
# Print per-kernel resource usage (VGPRs / SGPRs / LDS / spills / occupancy) as
# compiler remarks during the normal build of this TU.
target_compile_options(collectives_benchmark PRIVATE -Rpass-analysis=kernel-resource-usage)

# Same benchmark with the push-kernel phase timing compiled in (MORI_PUSH_TIMING,
# see XLA/push_timing.hpp). Opt-in through the configure environment, since
# setup.py does not forward arbitrary -D options.
if(DEFINED ENV{MORI_PUSH_TIMING_BENCH})
  add_executable(collectives_benchmark_timing collective/XLA/collectives_benchmark.cpp)
  target_link_libraries(collectives_benchmark_timing mori_application_static mori_cco hip::host hip::device)
  target_compile_definitions(collectives_benchmark_timing PRIVATE MORI_PUSH_TIMING=1)
endif()

# Find MPI package (required by intra-node examples)
find_package(MPI REQUIRED)

add_executable(allreduce_example collective/intra_node/intra_node_example.cpp)
target_link_libraries(allreduce_example mori_collective MPI::MPI_CXX hip::host
                      hip::device)
target_include_directories(allreduce_example
                           PRIVATE ${CMAKE_SOURCE_DIR}/include)

add_executable(intra_node_benchmark
               collective/intra_node/intra_node_benchmark.cpp)
target_link_libraries(intra_node_benchmark mori_collective MPI::MPI_CXX
                      hip::host hip::device)
target_include_directories(intra_node_benchmark
                           PRIVATE ${CMAKE_SOURCE_DIR}/include)

# --- CCO examples ---
# The CCO LSA test variants (lsa_barrier / lsa_allreduce / lsa_memcheck) live in
# tests/cpp/cco/test_cco_lsa_*.cpp (auto-discovery harness). The C++ examples
# below are HIP, MPI-bootstrapped, and link mori_cco. LSA uses only cco.hpp; GDA
# uses only cco_scale_out.hpp and needs the NIC define for provider dispatch.
add_executable(cco_lsa_put cco/cpp/01_lsa_put.cpp)
set_source_files_properties(cco/cpp/01_lsa_put.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(cco_lsa_put PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cco_lsa_put mori_cco MPI::MPI_CXX hip::host hip::device)

add_executable(cco_gda_put cco/cpp/02_gda_put.cpp)
set_source_files_properties(cco/cpp/02_gda_put.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(cco_gda_put PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cco_gda_put mori_cco MPI::MPI_CXX hip::host hip::device)
if(MORI_DEVICE_NIC_DEFINE)
  target_compile_definitions(cco_gda_put PRIVATE ${MORI_DEVICE_NIC_DEFINE})
endif()

add_executable(cco_proxy_put cco/cpp/03_proxy_put.cpp)
set_source_files_properties(cco/cpp/03_proxy_put.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(cco_proxy_put PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cco_proxy_put mori_cco MPI::MPI_CXX hip::host hip::device)

# Add an $ORIGIN-relative rpath (kept alongside the build-tree rpath) so the
# binaries still find libmori_*.so after `pip install .` copies them to
# site-packages/mori/examples/cco/ (the libs live at site-packages/mori/).
set_target_properties(cco_lsa_put cco_gda_put cco_proxy_put
                      PROPERTIES BUILD_RPATH "$ORIGIN/../..;${ROCM_PATH}/lib")

# --- Application examples ---
add_executable(context application/context.cpp)
target_link_libraries(context mori_application hip::host hip::device)

# --- Benchmarks ---
add_executable(atomic_perf benchmarks/atomic_perf.cpp utils/args_parser.cpp)
target_include_directories(atomic_perf
                           PRIVATE ${CMAKE_SOURCE_DIR}/examples/utils)
target_link_libraries(atomic_perf mori_application hip::host hip::device)

add_shmem_example(accum_perf SOURCES benchmarks/accum_perf.cpp)
add_shmem_example(ibverbs_test SOURCES application/ibverbs_test.cpp)

add_executable(test_vmm_mpi_write utils/test_vmm_mpi_write.cpp)
target_link_libraries(test_vmm_mpi_write mori_application hip::host hip::device)

# ============================================================================
# Static-link SIOF reproducer for mori_shmem's GpuStatesAddrProvider registry
# ============================================================================
add_library(
  mori_shmem_for_siof_static STATIC
  ${CMAKE_SOURCE_DIR}/src/shmem/init.cpp
  ${CMAKE_SOURCE_DIR}/src/shmem/runtime.cpp
  ${CMAKE_SOURCE_DIR}/src/shmem/memory.cpp)
target_include_directories(
  mori_shmem_for_siof_static PUBLIC ${CMAKE_SOURCE_DIR}/include
                                    ${CMAKE_SOURCE_DIR})
target_link_libraries(mori_shmem_for_siof_static PUBLIC mori_application
                                                        mori_logging hip::host)

add_executable(static_link_siof_test shmem/static_link_siof_test.cpp)

# Test source is HIP — shmem.hpp's static_init block is gated on __HIPCC__ /
# __HIP__ / __CUDACC__ and emits the `_s_gpuStatesRegistrar` only when compiled
# as device code.
set_source_files_properties(shmem/static_link_siof_test.cpp PROPERTIES LANGUAGE
                                                                       HIP)

target_link_libraries(
  static_link_siof_test -Wl,--whole-archive mori_shmem_for_siof_static
  -Wl,--no-whole-archive hip::host)
