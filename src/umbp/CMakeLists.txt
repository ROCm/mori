# ---------------------------------------------------------------------------
# SPDK auto-detection: try pkg-config, enable if found. Search order: 1.
# SPDK_PKG_CONFIG_PATH (user override) 2. System pkg-config paths (e.g.
# /usr/local/lib/pkgconfig) 3. 3rdparty/spdk/build/lib/pkgconfig (local
# submodule build) Set USE_SPDK=OFF to force-disable even if SPDK is installed.
# ---------------------------------------------------------------------------
set(SPDK_PKG_CONFIG_PATH
    ""
    CACHE STRING "Custom pkg-config path for SPDK")
option(USE_SPDK "Enable SPDK support (auto-detected by default)" ON)

# Test/bench-only build switch.  Covers (1) observability counter increments
# inside distributed PoolClient and (2) virtual test seams (e.g.
# IssueBatchWrite) used by failure-injection unit tests.  OFF in release —
# counters compile away to (void)0; seams stay non-virtual for inlining.
# Toggling this option changes class layout (vtable presence): test/release
# object files MUST NOT be mixed-linked.
option(MORI_UMBP_TESTING
       "Enable PoolClient counters + virtual test seams for tests/bench" OFF)

set(HAVE_SPDK FALSE)
if(USE_SPDK)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    # Save and restore PKG_CONFIG_PATH so we don't leak changes.
    set(_spdk_orig_pc_path "$ENV{PKG_CONFIG_PATH}")

    if(SPDK_PKG_CONFIG_PATH)
      set(ENV{PKG_CONFIG_PATH} "${SPDK_PKG_CONFIG_PATH}:${_spdk_orig_pc_path}")
    endif()

    # Try 1: system / user-specified pkg-config paths
    execute_process(
      COMMAND pkg-config --cflags spdk_event spdk_event_bdev spdk_env_dpdk
      OUTPUT_VARIABLE SPDK_CFLAGS
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE SPDK_CFLAGS_RC
      ERROR_QUIET)
    execute_process(
      COMMAND pkg-config --libs --static spdk_event spdk_event_bdev
              spdk_env_dpdk
      OUTPUT_VARIABLE SPDK_LDFLAGS
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE SPDK_LDFLAGS_RC
      ERROR_QUIET)

    if(SPDK_CFLAGS_RC EQUAL 0 AND SPDK_LDFLAGS_RC EQUAL 0)
      set(HAVE_SPDK TRUE)
    endif()

    # Try 2: fallback to 3rdparty/spdk local build (from tools/setup_spdk.sh)
    if(NOT HAVE_SPDK)
      set(_spdk_3rdparty_pc
          "${CMAKE_CURRENT_SOURCE_DIR}/../../3rdparty/spdk/build/lib/pkgconfig")
      get_filename_component(_spdk_3rdparty_pc "${_spdk_3rdparty_pc}" ABSOLUTE)
      if(EXISTS "${_spdk_3rdparty_pc}/spdk_event.pc")
        set(ENV{PKG_CONFIG_PATH} "${_spdk_3rdparty_pc}:${_spdk_orig_pc_path}")
        execute_process(
          COMMAND pkg-config --cflags spdk_event spdk_event_bdev spdk_env_dpdk
          OUTPUT_VARIABLE SPDK_CFLAGS
          OUTPUT_STRIP_TRAILING_WHITESPACE
          RESULT_VARIABLE SPDK_CFLAGS_RC
          ERROR_QUIET)
        execute_process(
          COMMAND pkg-config --libs --static spdk_event spdk_event_bdev
                  spdk_env_dpdk
          OUTPUT_VARIABLE SPDK_LDFLAGS
          OUTPUT_STRIP_TRAILING_WHITESPACE
          RESULT_VARIABLE SPDK_LDFLAGS_RC
          ERROR_QUIET)
        if(SPDK_CFLAGS_RC EQUAL 0 AND SPDK_LDFLAGS_RC EQUAL 0)
          set(HAVE_SPDK TRUE)
          message(STATUS "[UMBP] SPDK found via 3rdparty/spdk local build")
        endif()
      endif()
    endif()

    set(ENV{PKG_CONFIG_PATH} "${_spdk_orig_pc_path}")
  endif()

  if(HAVE_SPDK)
    message(STATUS "[UMBP] SPDK detected via pkg-config — SPDK support ENABLED")
    message(STATUS "[UMBP] SPDK CFLAGS: ${SPDK_CFLAGS}")
    message(STATUS "[UMBP] SPDK LDFLAGS: ${SPDK_LDFLAGS}")
  else()
    message(STATUS "[UMBP] SPDK not found — SPDK support DISABLED (POSIX only)")
    message(
      STATUS "[UMBP]   To enable: run tools/setup_spdk.sh, then reconfigure.")
  endif()
endif()

# Core static library
set(UMBP_CORE_SRCS
    common/device_copy.cpp
    storage/io/storage_io_driver.cpp
    storage/io/posix_storage_io_driver.cpp
    storage/io/io_uring_storage_io_driver.cpp
    local/tiers/segment/segment_format.cpp
    local/tiers/segment/segment_index.cpp
    local/tiers/segment/segment_scanner.cpp
    local/tiers/segment/segment_writer.cpp
    local/tiers/tier_backend.cpp
    local/tiers/host_registration.cpp
    local/tiers/device_gather.hip
    local/host_mem_allocator.cpp
    local/tiers/ssd_tier.cpp
    local/tiers/sharded_ssd_tier.cpp
    local/tiers/ssd_backend_factory.cpp
    storage/spdk/offset_allocator.cpp)

# SPDK Proxy client (shared memory IPC, no SPDK dependency — Linux only)
if(UNIX)
  list(APPEND UMBP_CORE_SRCS storage/spdk/proxy/spdk_proxy_shm.cpp
       local/tiers/spdk_proxy_tier.cpp)
endif()

if(HAVE_SPDK)
  list(APPEND UMBP_CORE_SRCS storage/spdk/spdk_env.cpp
       local/tiers/spdk_ssd_tier.cpp)
endif()

add_library(umbp_core STATIC ${UMBP_CORE_SRCS})
target_include_directories(umbp_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(umbp_core PRIVATE pthread)
# The tiers register their regions for GPU access and gather scattered copies
# in a kernel, so the core library needs the HIP runtime. PUBLIC because no
# tier header exposes HIP types but device_gather.hip is linked in.
target_link_libraries(umbp_core PUBLIC hip::host)
# hsa_batch_copy.cpp drives ROCr's batch copy directly.
find_package(hsa-runtime64 REQUIRED)
add_library(umbp_hsa_batch STATIC local/tiers/hsa_batch_copy.cpp)
set_target_properties(umbp_hsa_batch PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(umbp_hsa_batch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(umbp_hsa_batch PUBLIC cxx_std_17)
target_link_libraries(umbp_hsa_batch PUBLIC hip::host hsa-runtime64::hsa-runtime64 mori_logging)
target_link_libraries(umbp_core PUBLIC umbp_hsa_batch)
if(UNIX)
  target_link_libraries(umbp_core PRIVATE rt)
endif()

if(HAVE_SPDK)
  target_compile_definitions(umbp_core PUBLIC USE_SPDK)
  separate_arguments(SPDK_CFLAGS_LIST UNIX_COMMAND "${SPDK_CFLAGS}")
  target_compile_options(umbp_core PUBLIC ${SPDK_CFLAGS_LIST})

  separate_arguments(SPDK_LDFLAGS_LIST UNIX_COMMAND "${SPDK_LDFLAGS}")
  target_link_libraries(
    umbp_core
    PUBLIC -Wl,--whole-archive
           ${SPDK_LDFLAGS_LIST}
           -Wl,--no-whole-archive
           -lisal
           -lisal_crypto
           -lssl
           -lcrypto
           -lfuse3
           -lnuma
           -ldl
           -lrt
           -luuid
           -lm
           -laio
           -lpthread
           -lelf)

  # SPDK Proxy daemon (owns SPDK, serves ranks via SHM IPC)
  add_executable(spdk_proxy storage/spdk/proxy/spdk_proxy_daemon.cpp)
  target_link_libraries(spdk_proxy PRIVATE umbp_core)
  set_target_properties(spdk_proxy PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                             BUILD_WITH_INSTALL_RPATH TRUE)
endif()

# Python bindings are registered in src/pybind/pybind_umbp.cpp (compiled into
# their own module, libmori_umbp_pybinds, when BUILD_UMBP=ON)

# =============================================================================
# UMBP Master Control Plane — CMake Build (requires gRPC + Protobuf)
# =============================================================================

find_package(Protobuf QUIET)
find_package(gRPC CONFIG QUIET)

# This branch wires distributed PoolClient support directly into umbp_common, so
# gRPC + Protobuf are a required build dependency here.
# UMBP only opens insecure channels, so gRPC's unsecure flavor is enough, and it
# brings no TLS library into the process (or into the published wheel).
if(TARGET gRPC::grpc++_unsecure)
  set(_GRPCPP_LIB gRPC::grpc++_unsecure)
elseif(TARGET gRPC::grpc++)
  set(_GRPCPP_LIB gRPC::grpc++)
elseif(TARGET grpc++)
  set(_GRPCPP_LIB grpc++)
else()
  find_path(GRPC_INCLUDE_DIR grpcpp/grpcpp.h REQUIRED)
  find_library(GRPCPP_LIBRARY NAMES grpc++ REQUIRED)
  find_library(GRPC_LIBRARY NAMES grpc REQUIRED)
  find_library(GPR_LIBRARY NAMES gpr REQUIRED)

  add_library(gRPC::grpc++ UNKNOWN IMPORTED)
  set_target_properties(
    gRPC::grpc++
    PROPERTIES IMPORTED_LOCATION "${GRPCPP_LIBRARY}"
               INTERFACE_INCLUDE_DIRECTORIES "${GRPC_INCLUDE_DIR}"
               INTERFACE_LINK_LIBRARIES "${GRPC_LIBRARY};${GPR_LIBRARY}")
  set(_GRPCPP_LIB gRPC::grpc++)
endif()

find_library(_PROTOBUF_LIB NAMES protobuf libprotobuf REQUIRED)
get_filename_component(_PROTOBUF_LIB_DIR "${_PROTOBUF_LIB}" DIRECTORY)
get_filename_component(_PROTOBUF_PREFIX "${_PROTOBUF_LIB_DIR}" DIRECTORY)
find_path(_PROTOBUF_INCLUDE_DIR google/protobuf/message.h
          HINTS "${_PROTOBUF_PREFIX}/include" REQUIRED)
set(_PROTOBUF_LIBS "${_PROTOBUF_LIB}")
message(STATUS "UMBP protobuf lib: ${_PROTOBUF_LIBS}")
message(STATUS "UMBP protobuf include: ${_PROTOBUF_INCLUDE_DIR}")

set(_PROTOBUF_PROTOC "${Protobuf_PROTOC_EXECUTABLE}")
if(NOT _PROTOBUF_PROTOC)
  set(_PROTOBUF_PROTOC "${PROTOBUF_PROTOC_EXECUTABLE}")
endif()
if(NOT _PROTOBUF_PROTOC)
  find_program(_PROTOBUF_PROTOC protoc HINTS "${_PROTOBUF_PREFIX}/bin" REQUIRED)
endif()
message(STATUS "UMBP protoc: ${_PROTOBUF_PROTOC}")

if(TARGET gRPC::grpc_cpp_plugin)
  set(_GRPC_CPP_PLUGIN $<TARGET_FILE:gRPC::grpc_cpp_plugin>)
elseif(TARGET grpc_cpp_plugin)
  set(_GRPC_CPP_PLUGIN $<TARGET_FILE:grpc_cpp_plugin>)
else()
  find_program(_GRPC_CPP_PLUGIN grpc_cpp_plugin REQUIRED)
endif()

execute_process(
  COMMAND ${_PROTOBUF_PROTOC} --version
  OUTPUT_VARIABLE _PROTOC_VERSION_OUTPUT
  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
  RESULT_VARIABLE _PROTOC_RC)
if(NOT _PROTOC_RC EQUAL 0)
  message(FATAL_ERROR "[UMBP] protoc failed to run.")
endif()

string(REGEX MATCH "[0-9]+\\.[0-9]+" _PROTOC_MM "${_PROTOC_VERSION_OUTPUT}")
set(_PROTOBUF_MM "")
if(EXISTS "${_PROTOBUF_INCLUDE_DIR}/google/protobuf/stubs/common.h")
  file(STRINGS "${_PROTOBUF_INCLUDE_DIR}/google/protobuf/stubs/common.h"
       _PB_VER_LINE REGEX "^#define GOOGLE_PROTOBUF_VERSION [0-9]+")
  if(_PB_VER_LINE)
    string(REGEX MATCH "[0-9]+" _PB_VER_NUM "${_PB_VER_LINE}")
    math(EXPR _PB_MAJOR "${_PB_VER_NUM} / 1000000")
    math(EXPR _PB_MINOR "(${_PB_VER_NUM} / 1000) % 1000")
    set(_PROTOBUF_MM "${_PB_MAJOR}.${_PB_MINOR}")
  endif()
endif()
if(NOT _PROTOBUF_MM AND DEFINED Protobuf_VERSION)
  string(REGEX MATCH "^[0-9]+\\.[0-9]+" _PROTOBUF_MM "${Protobuf_VERSION}")
endif()
message(
  STATUS
    "[UMBP] protoc version: ${_PROTOC_VERSION_OUTPUT} (${_PROTOC_MM}), libprotobuf headers: ${_PROTOBUF_MM}"
)
if(_PROTOC_MM
   AND _PROTOBUF_MM
   AND NOT _PROTOC_MM STREQUAL _PROTOBUF_MM)
  message(
    FATAL_ERROR
      "[UMBP] protoc ${_PROTOC_MM} vs libprotobuf ${_PROTOBUF_MM} mismatch.")
elseif(NOT _PROTOBUF_MM)
  message(FATAL_ERROR "[UMBP] cannot determine libprotobuf header version.")
endif()

# umbp_peer.proto declares a proto3 `optional` field. protoc only accepts that
# behind an opt-in flag before 3.15, and Dockerfile.dev still pins Ubuntu
# jammy's 3.12.
set(_PROTOC_PROTO3_OPTIONAL_ARGS)
if(_PROTOC_MM VERSION_LESS "3.15")
  list(APPEND _PROTOC_PROTO3_OPTIONAL_ARGS --experimental_allow_proto3_optional)
  message(
    STATUS
      "[UMBP] protoc ${_PROTOC_MM} < 3.15 — enabling --experimental_allow_proto3_optional"
  )
endif()

message(
  STATUS "[UMBP] gRPC + Protobuf found — distributed control plane ENABLED")

# ---------- Proto compilation -------------------------------------------------

set(UMBP_PROTO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/distributed/proto")
set(UMBP_PROTO_FILE "${UMBP_PROTO_DIR}/umbp.proto")
set(UMBP_PEER_PROTO_FILE "${UMBP_PROTO_DIR}/umbp_peer.proto")
set(UMBP_STANDALONE_PROTO_FILE "${UMBP_PROTO_DIR}/umbp_standalone.proto")
set(UMBP_WORKLOAD_PROTO_FILE "${UMBP_PROTO_DIR}/umbp_workload.proto")
set(UMBP_PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/proto_gen")
file(MAKE_DIRECTORY ${UMBP_PROTO_GEN_DIR})

set(UMBP_PROTO_SRCS "${UMBP_PROTO_GEN_DIR}/umbp.pb.cc")
set(UMBP_PROTO_HDRS "${UMBP_PROTO_GEN_DIR}/umbp.pb.h")
set(UMBP_GRPC_SRCS "${UMBP_PROTO_GEN_DIR}/umbp.grpc.pb.cc")
set(UMBP_GRPC_HDRS "${UMBP_PROTO_GEN_DIR}/umbp.grpc.pb.h")

set(UMBP_PEER_PROTO_SRCS "${UMBP_PROTO_GEN_DIR}/umbp_peer.pb.cc")
set(UMBP_PEER_PROTO_HDRS "${UMBP_PROTO_GEN_DIR}/umbp_peer.pb.h")
set(UMBP_PEER_GRPC_SRCS "${UMBP_PROTO_GEN_DIR}/umbp_peer.grpc.pb.cc")
set(UMBP_PEER_GRPC_HDRS "${UMBP_PROTO_GEN_DIR}/umbp_peer.grpc.pb.h")

set(UMBP_STANDALONE_PROTO_SRCS "${UMBP_PROTO_GEN_DIR}/umbp_standalone.pb.cc")
set(UMBP_STANDALONE_PROTO_HDRS "${UMBP_PROTO_GEN_DIR}/umbp_standalone.pb.h")
set(UMBP_STANDALONE_GRPC_SRCS "${UMBP_PROTO_GEN_DIR}/umbp_standalone.grpc.pb.cc")
set(UMBP_STANDALONE_GRPC_HDRS "${UMBP_PROTO_GEN_DIR}/umbp_standalone.grpc.pb.h")

set(UMBP_L1_PROTO_FILE "${UMBP_PROTO_DIR}/umbp_l1.proto")
set(UMBP_L1_PROTO_SRCS "${UMBP_PROTO_GEN_DIR}/umbp_l1.pb.cc")
set(UMBP_L1_PROTO_HDRS "${UMBP_PROTO_GEN_DIR}/umbp_l1.pb.h")
set(UMBP_L1_GRPC_SRCS "${UMBP_PROTO_GEN_DIR}/umbp_l1.grpc.pb.cc")
set(UMBP_L1_GRPC_HDRS "${UMBP_PROTO_GEN_DIR}/umbp_l1.grpc.pb.h")

set(UMBP_WORKLOAD_PROTO_SRCS "${UMBP_PROTO_GEN_DIR}/umbp_workload.pb.cc")
set(UMBP_WORKLOAD_PROTO_HDRS "${UMBP_PROTO_GEN_DIR}/umbp_workload.pb.h")

add_custom_command(
  OUTPUT ${UMBP_PROTO_SRCS} ${UMBP_PROTO_HDRS} ${UMBP_GRPC_SRCS}
         ${UMBP_GRPC_HDRS}
  COMMAND
    ${_PROTOBUF_PROTOC} --proto_path=${UMBP_PROTO_DIR}
    --cpp_out=${UMBP_PROTO_GEN_DIR} --grpc_out=${UMBP_PROTO_GEN_DIR}
    --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN}
    ${_PROTOC_PROTO3_OPTIONAL_ARGS} ${UMBP_PROTO_FILE}
  DEPENDS ${UMBP_PROTO_FILE}
  COMMENT "Generating UMBP protobuf/gRPC C++ sources"
  VERBATIM)

add_custom_command(
  OUTPUT ${UMBP_PEER_PROTO_SRCS} ${UMBP_PEER_PROTO_HDRS} ${UMBP_PEER_GRPC_SRCS}
         ${UMBP_PEER_GRPC_HDRS}
  COMMAND
    ${_PROTOBUF_PROTOC} --proto_path=${UMBP_PROTO_DIR}
    --cpp_out=${UMBP_PROTO_GEN_DIR} --grpc_out=${UMBP_PROTO_GEN_DIR}
    --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN}
    ${_PROTOC_PROTO3_OPTIONAL_ARGS} ${UMBP_PEER_PROTO_FILE}
  # umbp_peer.proto imports umbp.proto for shared types (TierType, PageLocation,
  # BufferMemoryDesc) — protoc reads it at generation time and the generated
  # peer headers include "umbp.pb.h", so the peer generation depends on the
  # master proto being present and current.
  DEPENDS ${UMBP_PEER_PROTO_FILE} ${UMBP_PROTO_FILE} ${UMBP_PROTO_HDRS}
  COMMENT "Generating UMBP Peer protobuf/gRPC C++ sources"
  VERBATIM)

add_custom_command(
  OUTPUT ${UMBP_STANDALONE_PROTO_SRCS} ${UMBP_STANDALONE_PROTO_HDRS}
         ${UMBP_STANDALONE_GRPC_SRCS} ${UMBP_STANDALONE_GRPC_HDRS}
  COMMAND
    ${_PROTOBUF_PROTOC} --proto_path=${UMBP_PROTO_DIR}
    --cpp_out=${UMBP_PROTO_GEN_DIR} --grpc_out=${UMBP_PROTO_GEN_DIR}
    --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN}
    ${_PROTOC_PROTO3_OPTIONAL_ARGS} ${UMBP_STANDALONE_PROTO_FILE}
  DEPENDS ${UMBP_STANDALONE_PROTO_FILE} ${UMBP_PROTO_FILE} ${UMBP_PROTO_HDRS}
  COMMENT "Generating UMBP Standalone protobuf/gRPC C++ sources"
  VERBATIM)

add_custom_command(
  OUTPUT ${UMBP_WORKLOAD_PROTO_SRCS} ${UMBP_WORKLOAD_PROTO_HDRS}
  COMMAND
    ${_PROTOBUF_PROTOC} --proto_path=${UMBP_PROTO_DIR}
    --cpp_out=${UMBP_PROTO_GEN_DIR} ${_PROTOC_PROTO3_OPTIONAL_ARGS}
    ${UMBP_WORKLOAD_PROTO_FILE}
  DEPENDS ${UMBP_WORKLOAD_PROTO_FILE}
  COMMENT "Generating UMBP workload trace protobuf C++ sources"
  VERBATIM)
add_custom_target(umbp_workload_proto
                  DEPENDS ${UMBP_WORKLOAD_PROTO_SRCS}
                          ${UMBP_WORKLOAD_PROTO_HDRS})

# ---------- Static library: umbp_common ---------------------------------------
set(UMBP_INDEXER_SRCS "${UMBP_PROTO_GEN_DIR}/sgl_kv_indexer.pb.cc"
                      "${UMBP_PROTO_GEN_DIR}/sgl_kv_indexer.grpc.pb.cc")
add_custom_command(
  OUTPUT ${UMBP_INDEXER_SRCS}
         "${UMBP_PROTO_GEN_DIR}/sgl_kv_indexer.pb.h"
         "${UMBP_PROTO_GEN_DIR}/sgl_kv_indexer.grpc.pb.h"
  COMMAND
    ${_PROTOBUF_PROTOC} --proto_path=${UMBP_PROTO_DIR}
    --cpp_out=${UMBP_PROTO_GEN_DIR} --grpc_out=${UMBP_PROTO_GEN_DIR}
    --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN}
    ${_PROTOC_PROTO3_OPTIONAL_ARGS} ${UMBP_PROTO_DIR}/sgl_kv_indexer.proto
  DEPENDS ${UMBP_PROTO_DIR}/sgl_kv_indexer.proto
  COMMENT "Generating SGLang KV Indexer C++ sources"
  VERBATIM)

add_custom_command(
  OUTPUT ${UMBP_L1_PROTO_SRCS} ${UMBP_L1_PROTO_HDRS} ${UMBP_L1_GRPC_SRCS}
         ${UMBP_L1_GRPC_HDRS}
  COMMAND
    ${_PROTOBUF_PROTOC} --proto_path=${UMBP_PROTO_DIR}
    --cpp_out=${UMBP_PROTO_GEN_DIR} --grpc_out=${UMBP_PROTO_GEN_DIR}
    --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN}
    ${_PROTOC_PROTO3_OPTIONAL_ARGS} ${UMBP_L1_PROTO_FILE}
  DEPENDS ${UMBP_L1_PROTO_FILE}
  COMMENT "Generating UMBP L1 pool protobuf/gRPC C++ sources"
  VERBATIM)

# Shared between PoolClient integration and standalone control-plane tools.

add_library(
  umbp_common STATIC
  ${UMBP_PROTO_SRCS}
  ${UMBP_GRPC_SRCS}
  ${UMBP_PEER_PROTO_SRCS}
  ${UMBP_PEER_GRPC_SRCS}
  ${UMBP_STANDALONE_PROTO_SRCS}
  ${UMBP_STANDALONE_GRPC_SRCS}
  ${UMBP_WORKLOAD_PROTO_SRCS}
  ${UMBP_INDEXER_SRCS}
  # Trace capture is a client feature: PoolClient records live traffic when
  # UMBP_WORKLOAD_TRACE_PATH is set, so the writer ships with the library. The
  # rest of the workload harness drives benchmarks and lives in
  # umbp_workload_bench instead.
  distributed/benchmark/workload_trace.cpp
  distributed/benchmark/workload_trace_recorder.cpp
  distributed/master/in_memory_master_metadata_store.cpp
  distributed/master/master_metadata_store_factory.cpp
  distributed/master/master_server.cpp
  distributed/master/master_client.cpp
  distributed/master/rpc_latency_timer.cpp
  distributed/master/eviction_manager.cpp
  distributed/master/evict_strategy.cpp
  distributed/routing/router.cpp
  distributed/routing/route_get_strategy.cpp
  distributed/routing/route_put_strategy.cpp
  distributed/metrics/component_metrics.cpp
  distributed/metrics/prometheus_metric_sink.cpp
  distributed/metrics/activity_summary.cpp
  distributed/peer/backend/page_backend.cpp
  distributed/peer/backend/hbm_backend.cpp
  distributed/peer/backend/ssd_backend.cpp
  distributed/peer/backend/instrumented_backend.cpp
  sim/sim.cpp
  sim/sim_pool_platform.cpp
  sim/ssd.cpp
  sim/peer.cpp
  sim/trace.cpp
  distributed/transfer/transfer_engine.cpp
  distributed/transfer/mori_io_engine.cpp
  distributed/transfer/local_copy_engine.cpp
  distributed/transfer/hbm_copy_engine.cpp
  distributed/transfer/posix_engine.cpp
  distributed/transfer/restore_scheduler.cpp
  distributed/transfer/composite_transfer_engine.cpp
  distributed/peer/ssd/peer_ssd_manager.cpp
  distributed/pool/policy_config.cpp
  distributed/pool/tier_graph.cpp
  distributed/pool/tier_transition.cpp
  distributed/pool/peer_pool.cpp
  distributed/peer/peer_service.cpp
  distributed/pool_client.cpp
  distributed/pool_platform.cpp
  distributed/distributed_client.cpp
  standalone/external_kv_identity_client.cpp
  standalone/ipc.cpp
  standalone/l1_backing_store.cpp
  standalone/standalone_process_client.cpp
  standalone/standalone_server.cpp)
add_dependencies(umbp_common umbp_workload_proto)

target_include_directories(
  umbp_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${UMBP_PROTO_GEN_DIR}
                     ${_PROTOBUF_INCLUDE_DIR})

# mori_io pulls in Torch headers, which can shadow the protobuf headers used by
# protoc. Expose only the resolved google/ subtree ahead of Torch's includes.
set(_PROTOBUF_COMPAT_DIR "${CMAKE_CURRENT_BINARY_DIR}/protobuf_compat")
if(NOT EXISTS "${_PROTOBUF_COMPAT_DIR}/google")
  file(MAKE_DIRECTORY "${_PROTOBUF_COMPAT_DIR}")
  file(CREATE_LINK "${_PROTOBUF_INCLUDE_DIR}/google"
       "${_PROTOBUF_COMPAT_DIR}/google" SYMBOLIC)
endif()
target_include_directories(umbp_common BEFORE PUBLIC "${_PROTOBUF_COMPAT_DIR}")

# umbp_core provides the SSD tier backend (SSDTier/TierBackend) that
# PeerSsdManager builds on.  This is the one new link dependency the SSD-tier
# redesign introduces (umbp_core does not depend on umbp_common, so no cycle).
target_link_libraries(
  umbp_common PUBLIC mori_logging mori_io mori_metrics umbp_core
                     ${_PROTOBUF_LIBS} ${_GRPCPP_LIB})

target_compile_features(umbp_common PUBLIC cxx_std_17)

# ---------- L1 block pools ---------------------------------------------------
# UMBP-owned GPU KV memory with its slot table and cross-pool fetch. A library
# of its own so an engine process can load the client without the rest of the
# distributed stack (mori_io, the master/peer protos).
add_library(umbp_l1 STATIC ${UMBP_L1_PROTO_SRCS} ${UMBP_L1_GRPC_SRCS} l1/l1_pool.cpp
                           l1/l1_service.cpp l1/l1_fabric.cpp)
set_target_properties(umbp_l1 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(
  umbp_l1 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${UMBP_PROTO_GEN_DIR}
                 ${_PROTOBUF_INCLUDE_DIR})
target_include_directories(umbp_l1 BEFORE PUBLIC "${_PROTOBUF_COMPAT_DIR}")
target_link_libraries(umbp_l1 PUBLIC mori_logging hip::host umbp_hsa_batch mori_fabric_helpers ${_PROTOBUF_LIBS}
                                     ${_GRPCPP_LIB})
target_compile_features(umbp_l1 PUBLIC cxx_std_17)
target_link_libraries(umbp_common PUBLIC umbp_l1)

option(BUILD_UMBP_L1_PYTHON "Build the mori_umbp_l1 Python client module" OFF)
if(BUILD_UMBP_L1_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import pybind11; print(pybind11.get_include())"
    OUTPUT_VARIABLE _UMBP_L1_PYBIND11_INCLUDE
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _umbp_l1_pybind11_result)
  if(NOT _umbp_l1_pybind11_result EQUAL 0)
    message(FATAL_ERROR "BUILD_UMBP_L1_PYTHON needs pybind11 in ${Python_EXECUTABLE}")
  endif()
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c
            "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    OUTPUT_VARIABLE _UMBP_L1_EXT_SUFFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  add_library(mori_umbp_l1 MODULE l1/pybind_l1.cpp)
  set_target_properties(
    mori_umbp_l1
    PROPERTIES PREFIX ""
               SUFFIX "${_UMBP_L1_EXT_SUFFIX}"
               CXX_VISIBILITY_PRESET hidden
               BUILD_RPATH "${ROCM_PATH}/lib"
               INSTALL_RPATH "${ROCM_PATH}/lib")
  target_include_directories(mori_umbp_l1 PRIVATE ${Python_INCLUDE_DIRS}
                                                  ${_UMBP_L1_PYBIND11_INCLUDE})
  target_link_libraries(mori_umbp_l1 PRIVATE umbp_l1)
  # Hide definitions from the static L1/fabric libraries as well as the pybind
  # object. An application's older libmori_io may export identically named
  # helpers with incompatible C++ layouts (for example ReadVpodKey).
  # PyInit_mori_umbp_l1 lives in the module object and remains exported.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(mori_umbp_l1 PRIVATE LINKER:--exclude-libs,ALL)
  endif()
endif()

# ---------- Optional hipfile GDS transfer engine -----------------------------
# GdsEngine reads an SSD segment's byte range straight into GPU memory via
# hipFileRead (no host bounce). Compiled in when the hipfile headers are
# installed; a build without them keeps only the memory engines and the
# host-staged SSD path.
#
# HEADERS ONLY, NEVER -lhipfile.  umbp_common is linked into
# libmori_umbp_pybinds.so, so a link-time dependency here becomes a DT_NEEDED on
# that extension and `import mori.umbp` fails on any host whose ROCm ships without
# libhipfile — even for UMBP users who never use GDS. hipfile_dl.cpp dlopen's the
# library on first use instead, which keeps GDS working where it exists and
# costs nothing where it does not.
# GLOBAL so tests/cpp/umbp/distributed can still gate test_gds_engine on the
# same target; nothing links it.
#
# hipFile (https://github.com/ROCm/hipFile, MIT License) is the work of its
# authors and contributors; see the acknowledgement in gds_engine.h.
find_package(hipfile QUIET CONFIG GLOBAL)
if(TARGET hip::hipfile)
  message(STATUS "[UMBP] hipfile headers found — GDS transfer engine ENABLED "
                 "(libhipfile resolved at runtime via dlopen)")
  target_sources(umbp_common PRIVATE distributed/transfer/gds_engine.cpp
                                     distributed/transfer/hipfile_dl.cpp)
  get_target_property(_HIPFILE_INCLUDE_DIRS hip::hipfile
                      INTERFACE_INCLUDE_DIRECTORIES)
  if(_HIPFILE_INCLUDE_DIRS)
    target_include_directories(umbp_common PRIVATE ${_HIPFILE_INCLUDE_DIRS})
  endif()
  target_link_libraries(umbp_common PUBLIC ${CMAKE_DL_LIBS})
  target_compile_definitions(umbp_common PUBLIC UMBP_ENABLE_GDS)
else()
  message(STATUS "[UMBP] hipfile not found — GDS transfer engine disabled")
endif()

# ---------- Optional Redis / RESP master metadata backend --------------------
# Makes the master stateless by storing all metadata in an external RESP store
# (Redis / Dragonfly / Valkey). OFF by default so existing builds are
# unaffected; enable with -DUSE_REDIS_BACKEND=ON. The RESP client seam is built
# on hiredis (RespClient isolates the client library from the store).
option(USE_REDIS_BACKEND
       "Build the RESP-compatible Redis master metadata backend" OFF)
if(USE_REDIS_BACKEND)
  find_path(HIREDIS_INCLUDE_DIR hiredis/hiredis.h REQUIRED)
  find_library(HIREDIS_LIB NAMES hiredis REQUIRED)
  message(
    STATUS
      "UMBP Redis backend ENABLED (hiredis lib: ${HIREDIS_LIB}, include: ${HIREDIS_INCLUDE_DIR})"
  )

  # redis-plus-plus (3rdparty submodule) — the cluster/sentinel/pooling-capable
  # client the Redis backend standardizes on. Built from source so any build
  # image works without an extra system package; only the client library needs
  # a submodule (hiredis stays the system lib). Static + PIC (umbp_common is
  # linked into the shared pybind module), C++17, tests off. The store code does
  # not depend on it yet (that migration is a later step); building it here
  # de-risks the dependency (toolchain, -Werror, link) before the seam rebase.
  set(_REDISPP_DIR "${CMAKE_SOURCE_DIR}/3rdparty/redis-plus-plus")
  if(NOT EXISTS "${_REDISPP_DIR}/CMakeLists.txt")
    message(
      FATAL_ERROR
        "USE_REDIS_BACKEND=ON but 3rdparty/redis-plus-plus is empty; run "
        "'git submodule update --init --recursive 3rdparty/redis-plus-plus'")
  endif()
  set(REDIS_PLUS_PLUS_BUILD_TEST OFF CACHE BOOL "" FORCE)
  set(REDIS_PLUS_PLUS_BUILD_SHARED OFF CACHE BOOL "" FORCE)
  set(REDIS_PLUS_PLUS_BUILD_STATIC ON CACHE BOOL "" FORCE)
  set(REDIS_PLUS_PLUS_CXX_STANDARD 17 CACHE STRING "" FORCE)
  add_subdirectory("${_REDISPP_DIR}"
                   "${CMAKE_BINARY_DIR}/3rdparty/redis-plus-plus")

  target_sources(
    umbp_common PRIVATE distributed/master/redis/resp_client.cpp
                        distributed/master/redis/resp_cluster_client.cpp
                        distributed/master/redis_master_metadata_store.cpp)
  target_include_directories(umbp_common PRIVATE ${HIREDIS_INCLUDE_DIR})
  # redis++_static carries its own (and hiredis') include dirs; link it before
  # hiredis so the static archive's hiredis symbols resolve.
  target_link_libraries(umbp_common PUBLIC redis++_static ${HIREDIS_LIB})
  target_compile_definitions(umbp_common PUBLIC USE_REDIS_BACKEND)
endif()

if(MORI_UMBP_TESTING)
  target_compile_definitions(umbp_common PUBLIC MORI_UMBP_TESTING)
endif()

# NOTE: umbp_core no longer depends on umbp_common.  It holds the storage tiers
# (SSD/SPDK/segment) and the host allocator, none of which need gRPC/Protobuf;
# umbp_common's PeerSsdManager builds on them.  Targets that need the clients
# should link umbp_common directly.
target_link_libraries(umbp_core PUBLIC mori_logging)

# Factory: every client it can return (DistributedClient, StandaloneProcessClient)
# lives in umbp_common, so it belongs there too.  Which one a config selects --
# including the embedded deployment it synthesizes when a config names none --
# is decided at runtime in WithEmbeddedDefaults/CreateUMBPClient.
target_sources(umbp_common
               PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/umbp_client_factory.cpp)

# NIC limits are common to every registrant, but checking the AINIC limit reads
# the firmware with mori_application's ionic parser, which umbp_core (and so
# spdk_proxy) does not link; umbp_common reaches it through mori_io.
target_sources(umbp_common PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/common/nic_limits.cpp)

# ---------- Master executable -------------------------------------------------

add_executable(umbp_master distributed/bin/master_main.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(umbp_master PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(umbp_master PRIVATE umbp_common ${_PROTOBUF_LIBS}
                                          ${_GRPCPP_LIB})
set_target_properties(umbp_master PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                             BUILD_WITH_INSTALL_RPATH TRUE)

# ---------- Client executable -------------------------------------------------

add_executable(umbp_client distributed/bin/client_main.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(umbp_client PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(umbp_client PRIVATE umbp_common ${_PROTOBUF_LIBS}
                                          ${_GRPCPP_LIB})
set_target_properties(umbp_client PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                             BUILD_WITH_INSTALL_RPATH TRUE)

# ---------- Workload harness for benchmarks ----------------------------------
# Generates synthetic workloads, replays traces, and drives them against a
# client. Nothing in the data path needs it, so it stays out of umbp_common and
# is linked only by the benchmark tool and the tests that exercise it.
add_library(
  umbp_workload_bench STATIC
  distributed/benchmark/payload.cpp
  distributed/benchmark/workload_source.cpp
  distributed/benchmark/workload_runner.cpp)
add_dependencies(umbp_workload_bench umbp_workload_proto)
target_link_libraries(umbp_workload_bench PUBLIC umbp_common)
target_compile_features(umbp_workload_bench PUBLIC cxx_std_17)

# ---------- Distributed tier-management benchmark ---------------------------
# Manual synthetic/trace-replay tool. It starts an in-process master and real
# PoolClients, so it exercises routing, peer placement, transfer, heartbeat,
# capacity, and eviction without depending on an inference framework.
add_executable(umbp_tier_bench distributed/bin/tier_benchmark_main.cpp)
add_dependencies(umbp_tier_bench umbp_workload_proto)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(umbp_tier_bench PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(umbp_tier_bench PRIVATE umbp_workload_bench
                                               ${_PROTOBUF_LIBS}
                                               ${_GRPCPP_LIB})
set_target_properties(umbp_tier_bench PROPERTIES BUILD_RPATH "$ORIGIN"
                                                  INSTALL_RPATH "$ORIGIN"
                                                  BUILD_WITH_INSTALL_RPATH TRUE)

# Optional sampler for examples/umbp/calibrate.py; never linked into the runtime.
add_executable(umbp_sim_probe EXCLUDE_FROM_ALL sim/calibrate.cpp)
add_executable(umbp_sim_remote_probe EXCLUDE_FROM_ALL sim/calibrate_remote.cpp)
foreach(_probe IN ITEMS umbp_sim_probe umbp_sim_remote_probe)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_link_options(${_probe} PRIVATE -Wl,--no-as-needed)
  endif()
  target_link_libraries(${_probe} PRIVATE umbp_core umbp_common
                                         ${_PROTOBUF_LIBS} ${_GRPCPP_LIB})
endforeach()

# ---------- Standalone-process executable ------------------------------------

add_executable(umbp_standalone_server standalone/bin/standalone_server_main.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(umbp_standalone_server PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(umbp_standalone_server PRIVATE umbp_common ${_PROTOBUF_LIBS}
                                                     ${_GRPCPP_LIB})
set_target_properties(umbp_standalone_server PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                                        INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
                                                        BUILD_WITH_INSTALL_RPATH TRUE)

# UMBP unit tests live under tests/cpp/umbp (built when BUILD_TESTS=ON); they
# were previously duplicated here under src/umbp/tests with a second GoogleTest
# fetch.
