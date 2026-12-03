cmake_minimum_required(VERSION 3.19)

set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_FLAGS_O3DEBUG "-ggdb -O3")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(MORI_USE_LIBFABRIC "Build the OFI/libfabric backend (auto-skipped if libfabric is absent)" ON)

if(NOT DEFINED CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "")
  message(STATUS "Build type not set - defaulting to Release")
  set(CMAKE_BUILD_TYPE
      "Release"
      CACHE STRING "Choose build type" FORCE)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Version. setup.py passes MORI_VERSION, the package version (e.g. 1.2.6.dev67+gabc);
# a plain cmake build falls back to git describe. MORI_VERSION is what libmori_cco
# reports; its X.Y.Z is what find_package(mori) checks.
if(NOT MORI_VERSION)
  execute_process(
    COMMAND git describe --tags --dirty --match "v[0-9]*"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE MORI_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" MORI_VERSION_XYZ "${MORI_VERSION}")
if(NOT MORI_VERSION_XYZ)
  message(WARNING "No MORI_VERSION given and git describe found no vX.Y.Z tag; "
                  "versioning this build 0.0.0")
  set(MORI_VERSION 0.0.0)
  set(MORI_VERSION_XYZ 0.0.0)
endif()
message(STATUS "MORI version: ${MORI_VERSION}")

option(USE_ROCM "Whether to use rocm" ON)
option(USE_BNXT "Whether to use BNXT NIC" OFF)
option(USE_IONIC "Whether to use IONIC" OFF)
option(BUILD_EXAMPLES "Whether to build examples" ON)
option(BUILD_BENCHMARK "Whether to build benchmark targets" OFF)
# MPI is required by mpi_bootstrap, the C++ examples, and every benchmark
# target (all use the MPI multi-rank launcher), so default it on whenever
# either is enabled.
if(BUILD_EXAMPLES OR BUILD_BENCHMARK)
  set(_with_mpi_default ON)
else()
  set(_with_mpi_default OFF)
endif()
option(WITH_MPI
       "Enable MPI support (required for mpi_bootstrap, C++ examples, benchmarks)"
       ${_with_mpi_default})
option(BUILD_APPLICATION "Whether to build application library" ON)
option(BUILD_SHMEM "Whether to build shmem library" ON)
option(BUILD_CCO "Whether to build cco library" ON)

# ON by default. It costs ~6 KB of libmori_cco.so and no measurable build time,
# it adds no dependency (anvil.cpp and find_package(hsakmt REQUIRED) are both
# unconditional), and it creates no queue on its own -- MORI_ENABLE_SDMA still
# gates that at runtime, in ccoSdmaSetupCommQueues. What OFF buys is a build
# whose SDMA puts compile away to nothing and then silently move no bytes.
option(BUILD_CCO_SDMA "Compile the cco SDMA intra-node copy-engine path" ON)
if(BUILD_BENCHMARK AND NOT BUILD_CCO_SDMA)
  message(WARNING
    "BUILD_BENCHMARK=ON requires BUILD_CCO_SDMA=ON (cco benchmarks use ccoSdma); "
    "forcing BUILD_CCO_SDMA=ON.")
  set(BUILD_CCO_SDMA ON CACHE BOOL "Compile the cco SDMA intra-node copy-engine path" FORCE)
endif()

option(BUILD_OPS "Whether to build mori operation kernels" ON)
option(BUILD_IO "Whether to build mori io library" ON)
option(ENABLE_IO_FAULT_INJECTION
       "Compile MORI-IO verbs fault injection (tests only; never in production)" OFF)
option(BUILD_COLLECTIVE "Whether to build mori collective library" ON)
option(BUILD_PYBINDS "Whether to build mori python bindings" ON)
option(BUILD_XLA_FFI_OPS "Whether to build mori xla ffi python bindings" OFF)
option(BUILD_UMBP "Whether to build UMBP (Unified Memory/Bandwidth Pool)" OFF)
option(BUILD_METRICS "Whether to build the Prometheus metrics server module" ON)
option(BUILD_NETMON "Build ainic-netmon, the AINIC counter collector (tools/netmon)" ON)
option(BUILD_XGMI_NETMON "Build xgmi-netmon, the XGMI bandwidth recorder (tools/xgmi_netmon)" ON)
# OFF builds RAS out: every RAS call in the subsystems compiles to a no-op, and nothing links
# libmori_ras. ON builds the runtime in, still off until MORI_RAS_ENABLE=1.
option(BUILD_RAS "Whether to build the MORI RAS runtime" OFF)
option(BUILD_TESTS "Whether to build mori CPP tests" ON)
option(ENABLE_PROFILER "Enable kernel profiling" OFF)
option(ENABLE_DEBUG_PRINTF "Enable debug printf in device kernels" OFF)
option(ENABLE_STANDARD_MOE_ADAPT "Enable standard moe adapt" OFF)
option(BUILD_OPS_DEVICE "AOT compile EP kernels to .hsaco(requires hipcc)" OFF)
option(BUILD_CCO_PROXY
       "Build the ccoProxy host engine (cco host-proxy RDMA transport; ROCm, gfx942/gfx950)" ON)
option(BUILD_OPS_KIWI "Build the KIWI EP dispatch/combine kernels (ROCm only)" OFF)
option(MORI_MULTITHREAD_SUPPORT
       "Enable single-process multi-thread multi-GPU support in mori_shmem" OFF)

# ---------------------------------------------------------------------------
# Host NIC: all vendor-specific dv libraries (mlx5, bnxt_re, ionic) are loaded
# at runtime via dlopen. No compile-time library or header detection needed.
# ---------------------------------------------------------------------------
message(STATUS "Host NIC: all dv libraries loaded at runtime via dlopen")

if(DEFINED ENV{MORI_WITH_MPI})
  string(TOUPPER "$ENV{MORI_WITH_MPI}" _env_with_mpi)
  if(_env_with_mpi STREQUAL "ON")
    message(STATUS "MPI: enabled via MORI_WITH_MPI env")
    set(WITH_MPI
        ON
        CACHE BOOL "Enable MPI support" FORCE)
  else()
    message(STATUS "MPI: disabled via MORI_WITH_MPI env")
    set(WITH_MPI
        OFF
        CACHE BOOL "Enable MPI support" FORCE)
  endif()
endif()

if(BUILD_XLA_FFI_OPS)
  if(NOT BUILD_OPS_DEVICE)
    message(FATAL_ERROR "BUILD_XLA_FFI_OPS=ON requires BUILD_OPS_DEVICE=ON")
  endif()
  add_compile_definitions(BUILD_XLA_FFI_OPS)
  add_compile_options(-Wno-deprecated-literal-operator)
endif()

# ---------------------------------------------------------------------------
# Device NIC + GPU arch detection (reuse the shared module in cmake/)
# ---------------------------------------------------------------------------
include(${CMAKE_SOURCE_DIR}/cmake/MoriDetectDevice.cmake)
mori_detect_device_config()
# Device-side CQ layout is a compile-time choice but the host picks it at
# runtime from the firmware, so every target in the build must agree with what
# mori_detect_device_config() found.
if(MORI_IONIC_CCQE_DEFINE)
  add_compile_definitions(${MORI_IONIC_CCQE_DEFINE})
endif()
# Bridge: if user didn't set GPU_TARGETS explicitly, use the detected arch
if(NOT DEFINED GPU_TARGETS AND MORI_GPU_ARCH)
  set(GPU_TARGETS
      "${MORI_GPU_ARCH}"
      CACHE STRING "GPU architectures" FORCE)
endif()

message(STATUS "ENABLE_PROFILER = ${ENABLE_PROFILER}")
if(ENABLE_PROFILER)
  add_compile_definitions(ENABLE_PROFILER)
endif()

message(STATUS "ENABLE_DEBUG_PRINTF = ${ENABLE_DEBUG_PRINTF}")
if(ENABLE_DEBUG_PRINTF)
  add_compile_definitions(MORI_ENABLE_DEBUG_PRINTF)
endif()

message(STATUS "ENABLE_STANDARD_MOE_ADAPT = ${ENABLE_STANDARD_MOE_ADAPT}")
if(ENABLE_STANDARD_MOE_ADAPT)
  add_compile_definitions(ENABLE_STANDARD_MOE_ADAPT)
endif()

if(NOT DEFINED WARP_ACCUM_UNROLL)
  set(WARP_ACCUM_UNROLL 1)
endif()
message(STATUS "WARP_ACCUM_UNROLL is set to: ${WARP_ACCUM_UNROLL}")
add_definitions(-DWARP_ACCUM_UNROLL=${WARP_ACCUM_UNROLL})
add_definitions(-DHIP_ENABLE_WARP_SYNC_BUILTINS)
if(USE_ROCM)
  # Resolve ROCm before project(... HIP). Not via `hipconfig`: the rocm7.14
  # pytorch image ships a shim at /opt/venv/bin/hipconfig that shadows the real
  # one and always reports the pip rocm-sdk-core wheel dir, which has no CMake
  # configs — CMake then dies with "Failed to find HIP root directory".
  if(NOT DEFINED MORI_ROCM_PATH)
    if(DEFINED ROCM_PATH)
      set(MORI_ROCM_PATH "${ROCM_PATH}")
    elseif(DEFINED ENV{ROCM_PATH})
      set(MORI_ROCM_PATH "$ENV{ROCM_PATH}")
    elseif(DEFINED ENV{HIP_PATH})
      set(MORI_ROCM_PATH "$ENV{HIP_PATH}")
    else()
      set(MORI_ROCM_PATH "/opt/rocm")
    endif()
  endif()
  if(NOT EXISTS "${MORI_ROCM_PATH}/lib/cmake/hip-lang/hip-lang-config.cmake")
    message(FATAL_ERROR
      "No ROCm dev toolchain at '${MORI_ROCM_PATH}' "
      "(missing lib/cmake/hip-lang/hip-lang-config.cmake).\n"
      "Install the apt ROCm dev stack (see docker/Dockerfile.dev), or point at "
      "an existing install with -DROCM_PATH=<path>.")
  endif()
  message(STATUS "Mori ROCm path: ${MORI_ROCM_PATH}")
  set(ROCM_PATH "${MORI_ROCM_PATH}" CACHE PATH "ROCm root" FORCE)
  # CMakeDetermineHIPCompiler consults this (and only falls back to hipconfig).
  set(CMAKE_HIP_COMPILER_ROCM_ROOT "${MORI_ROCM_PATH}" CACHE PATH "" FORCE)
  # Pin the compiler too: the venv also shims amdclang++ into the wheel.
  if(NOT DEFINED CMAKE_HIP_COMPILER AND EXISTS "${MORI_ROCM_PATH}/llvm/bin/amdclang++")
    set(CMAKE_HIP_COMPILER "${MORI_ROCM_PATH}/llvm/bin/amdclang++" CACHE FILEPATH "" FORCE)
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${MORI_ROCM_PATH}")
  # RPATH the ROCm libdir so the installed libraries resolve libamdhip64 /
  # libhsa-runtime64 without the caller exporting LD_LIBRARY_PATH. Targets that
  # set their own RPATH repeat this (see src/*/CMakeLists.txt).
  list(APPEND CMAKE_INSTALL_RPATH "${MORI_ROCM_PATH}/lib")
  list(APPEND CMAKE_BUILD_RPATH "${MORI_ROCM_PATH}/lib")
  project(mori LANGUAGES HIP CXX C)
  find_package(hip REQUIRED)
  link_directories(${MORI_ROCM_PATH}/lib)

  if(DEFINED GPU_TARGETS)
    list(GET GPU_TARGETS 0 GPU_ARCH)
    message(STATUS "GPU_TARGETS: ${GPU_TARGETS}")
    # TODO: should iterate all archs
    if(GPU_ARCH MATCHES "^gfx8")
      add_definitions(-D__GFX8__=1)
    elseif(GPU_ARCH MATCHES "^gfx9")
      add_definitions(-D__GFX9__=1)
    endif()
    set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}")
  endif()
else()
  set(CUDA_HOME /usr/local/cuda)
  message(STATUS "CUDA_HOME: ${CUDA_HOME}")
  set(CUDAToolkit_Root
      ${CUDA_HOME}
      CACHE PATH "Root of Cuda Toolkit." FORCE)
  set(CMAKE_CUDA_COMPILER
      "${CUDA_HOME}/bin/nvcc"
      CACHE PATH "Root of Cuda Toolkit." FORCE)
  set(CMAKE_CUDA_FLAGS
      "--generate-code=arch=compute_70,code=[sm_70] --generate-code=arch=compute_80,code=[sm_80]"
  )
  message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")

  project(mori LANGUAGES CUDA CXX C)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -expt-relaxed-constexpr")
endif()

set(SPDLOG_BUILD_EXAMPLE
    OFF
    CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS
    OFF
    CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_BENCH
    OFF
    CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory(3rdparty/spdlog)
# Hide spdlog symbols to avoid cross-library symbol collisions. Both rocroller
# (via hipblaslt/TE) and MORI statically link spdlog; if both export spdlog
# symbols, MORI's spdlog calls can be interposed by rocroller's copy, causing
# heap corruption (free(): invalid size). Using the compiled spdlog library (not
# header-only) with hidden visibility ensures spdlog symbols stay internal to
# MORI's .so files.
set_target_properties(spdlog PROPERTIES CXX_VISIBILITY_PRESET hidden
                                        VISIBILITY_INLINES_HIDDEN ON)
# Silence the deprecated `operator"" _a` warning from the bundled fmt while
# compiling spdlog's own sources (see mori_logging below for consumers).
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-Wno-deprecated-literal-operator"
                        HAVE_WNO_DEPRECATED_LITERAL_OPERATOR)
if(HAVE_WNO_DEPRECATED_LITERAL_OPERATOR)
  target_compile_options(spdlog PRIVATE -Wno-deprecated-literal-operator)
endif()

add_library(mori_logging INTERFACE)
# Prefer the real pciutils header for PCI topology enumeration. The bundled
# 3rdparty/local_pci stub has a no-op pci_scan_bus, so if it shadows the system
# <pci/pci.h> the PCI tree is silently empty (breaks GPU/NIC affinity). Only fall
# back to the stub when pciutils-devel/libpci-dev is genuinely absent.
find_path(MORI_SYSTEM_PCI_HEADER pci/pci.h)
if(MORI_SYSTEM_PCI_HEADER)
  message(STATUS "Using system pciutils header: ${MORI_SYSTEM_PCI_HEADER}/pci/pci.h")
  target_include_directories(mori_logging INTERFACE include ${MORI_SYSTEM_PCI_HEADER})
else()
  message(WARNING "pciutils-devel/libpci-dev not found; using stub 3rdparty/local_pci "
                  "— PCI topology detection is DISABLED (GPU/NIC affinity will not work)")
  target_include_directories(mori_logging INTERFACE include 3rdparty/local_pci)
endif()
target_link_libraries(mori_logging INTERFACE spdlog::spdlog)

if(HAVE_WNO_DEPRECATED_LITERAL_OPERATOR)
  target_compile_options(mori_logging
                         INTERFACE -Wno-deprecated-literal-operator)
endif()

if(ENABLE_PROFILER)
  find_package(
    Python3
    COMPONENTS Interpreter
    REQUIRED)

  set(PROFILER_GEN_SCRIPT
      ${CMAKE_SOURCE_DIR}/tools/profiler/generate_profiler_bindings.py)
  set(PROFILER_OUTPUT_INCLUDE
      ${CMAKE_BINARY_DIR}/generated/include/mori/profiler)
  set(PROFILER_OUTPUT_PYBIND
      ${CMAKE_BINARY_DIR}/generated/src/pybind/profiler_bindings_generated.cpp)

  file(GLOB_RECURSE KERNEL_SOURCES ${CMAKE_SOURCE_DIR}/src/ops/*.cpp)

  message(STATUS "Generating profiler bindings at configure time...")
  execute_process(
    COMMAND
      ${Python3_EXECUTABLE} ${PROFILER_GEN_SCRIPT} ${CMAKE_SOURCE_DIR}
      ${CMAKE_SOURCE_DIR}/src ${PROFILER_OUTPUT_INCLUDE}
      ${PROFILER_OUTPUT_PYBIND}
    RESULT_VARIABLE PROFILER_GEN_RESULT
    OUTPUT_VARIABLE PROFILER_GEN_OUTPUT
    ERROR_VARIABLE PROFILER_GEN_ERROR)

  if(NOT PROFILER_GEN_RESULT EQUAL 0)
    message(
      FATAL_ERROR
        "Failed to generate profiler bindings:\nSTDOUT:\n${PROFILER_GEN_OUTPUT}\nSTDERR:\n${PROFILER_GEN_ERROR}"
    )
  endif()

  add_custom_command(
    OUTPUT ${PROFILER_OUTPUT_PYBIND}
    COMMAND
      ${Python3_EXECUTABLE} ${PROFILER_GEN_SCRIPT} ${CMAKE_SOURCE_DIR}
      ${CMAKE_SOURCE_DIR}/src ${PROFILER_OUTPUT_INCLUDE}
      ${PROFILER_OUTPUT_PYBIND}
    DEPENDS ${KERNEL_SOURCES} ${PROFILER_GEN_SCRIPT}
    COMMENT "Regenerating profiler bindings..."
    VERBATIM)

  add_custom_target(generate_profiler_bindings
                    DEPENDS ${PROFILER_OUTPUT_PYBIND})

  add_library(mori_profiler_interface INTERFACE)
  target_include_directories(mori_profiler_interface
                             INTERFACE ${CMAKE_BINARY_DIR}/generated/include)
  add_dependencies(mori_profiler_interface generate_profiler_bindings)
endif()

if(BUILD_EXAMPLES)
  set(BUILD_APPLICATION ON)
  add_subdirectory(examples)
endif()

if(BUILD_BENCHMARK)
  if(NOT BUILD_APPLICATION)
    message(FATAL_ERROR "BUILD_BENCHMARK=ON requires BUILD_APPLICATION=ON")
  endif()
  if(NOT BUILD_SHMEM)
    message(
      WARNING
        "BUILD_BENCHMARK=ON with BUILD_SHMEM=OFF: add_mori_benchmark_shmem targets will fail until BUILD_SHMEM is enabled"
    )
  endif()
  add_subdirectory(benchmark)
endif()

if(BUILD_APPLICATION)
  add_subdirectory(src/application)
endif()

if(BUILD_SHMEM)
  add_subdirectory(src/shmem)
endif()

# ccoProxy's host engine needs ROCm and cco; its device API is always part of
# cco_scale_out.hpp.
if(BUILD_CCO_PROXY AND NOT (USE_ROCM AND BUILD_CCO))
  message(STATUS "BUILD_CCO_PROXY: needs USE_ROCM and BUILD_CCO; ccoProxy host engine not built")
  set(BUILD_CCO_PROXY OFF)
endif()

if(BUILD_CCO)
  add_subdirectory(src/cco)
endif()

# JIT v2 host runtime. Host-only (HIP runtime API, no device code), so it needs
# no hipcc at build time — see docs/MORI_JIT_V2_DESIGN.md.
add_subdirectory(src/jit/v2)
add_subdirectory(src/ops/dispatch_combine_v2)

if(BUILD_OPS)
  add_subdirectory(src/ops)
endif()

if(BUILD_OPS_KIWI)
  if(NOT USE_ROCM)
    message(FATAL_ERROR "BUILD_OPS_KIWI=ON requires USE_ROCM=ON")
  endif()
  if(NOT BUILD_APPLICATION)
    message(FATAL_ERROR "BUILD_OPS_KIWI=ON requires BUILD_APPLICATION=ON")
  endif()
  add_subdirectory(src/kiwi)
  add_subdirectory(src/ops/dispatch_combine_kiwi)
endif()

if(BUILD_IO)
  add_subdirectory(src/io)
endif()

if(BUILD_COLLECTIVE)
  add_subdirectory(src/collective)
endif()

if(BUILD_PYBINDS)
  add_subdirectory(src/pybind)
endif()

if(BUILD_UMBP)
  add_subdirectory(src/umbp)
endif()

if(BUILD_METRICS)
  add_subdirectory(src/metrics)
endif()

if(BUILD_RAS)
  add_subdirectory(src/ras)
endif()
# ainic-netmon is a standalone C++ tool (libc + kernel headers only); it is built here so the
# wheel can ship it, but it does not link any mori library.
if(BUILD_NETMON)
  add_subdirectory(tools/netmon)
endif()
# xgmi-netmon: the same, for the XGMI links (libc only, links no mori library).
if(BUILD_XGMI_NETMON)
  add_subdirectory(tools/xgmi_netmon)
endif()

if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()

# ---------------------------------------------------------------------------
# Install rules
# ---------------------------------------------------------------------------
# Shared libraries
if(BUILD_APPLICATION)
  install(TARGETS mori_application LIBRARY DESTINATION lib)
endif()
if(BUILD_SHMEM)
  install(TARGETS mori_shmem LIBRARY DESTINATION lib)
endif()
if(BUILD_CCO)
  install(TARGETS mori_cco LIBRARY DESTINATION lib)
endif()
if(BUILD_OPS)
  install(TARGETS mori_ops LIBRARY DESTINATION lib)
endif()
if(BUILD_IO)
  install(TARGETS mori_io LIBRARY DESTINATION lib)
endif()
if(BUILD_METRICS)
  install(TARGETS mori_metrics LIBRARY DESTINATION lib)
endif()
if(BUILD_RAS)
  install(TARGETS mori_ras LIBRARY DESTINATION lib)
endif()

# Public headers
install(DIRECTORY include/mori DESTINATION include)

# CMake package config (enables find_package(mori) for external C++ users).
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/mori-config-version.cmake
  VERSION ${MORI_VERSION_XYZ}
  COMPATIBILITY SameMajorVersion)
# Build options that code compiled against the installed headers must match.
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/mori-build-options.cmake
     "set(MORI_BUILD_CCO_SDMA ${BUILD_CCO_SDMA})\n")
install(FILES cmake/mori-config.cmake cmake/MoriDetectDevice.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/mori-config-version.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/mori-build-options.cmake
        DESTINATION lib/cmake/mori)

# Logging (spdlog is statically linked, but install the shared lib if built)
if(TARGET spdlog)
  install(TARGETS spdlog ARCHIVE DESTINATION lib)
endif()
