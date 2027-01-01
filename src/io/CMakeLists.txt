set(MORI_IO_SOURCES
    engine.cpp
    peer_failure_tracker.cpp
    rdma/protocol.cpp
    rdma/backend_impl.cpp
    rdma/async_event_monitor.cpp
    rdma/executor.cpp
    rdma/common.cpp
    rdma/ledger.cpp
    sim/backend_impl.cpp
    xgmi/backend_impl.cpp
    xgmi/hip_resource_pool.cpp
    fabric/backend_impl.cpp
    fabric/torch_allocator.cpp)

# What others use of the FABRIC backend without loading the IO engine or RDMA:
# the native L1 pools take the copy planner, the topology checks and the SDMA
# copy; umbp_core's batch copy inside a node takes the HSA agent table and the
# signal pool it shares with the SDMA copy (fabric/hsa_agents.cpp).
add_library(mori_fabric_helpers STATIC fabric/copy_plan.cpp fabric/hsa_agents.cpp
                                       fabric/sdma_copy.cpp fabric/vpod_topology.cpp)
set_source_files_properties(fabric/copy_plan.cpp fabric/hsa_agents.cpp fabric/sdma_copy.cpp
                            fabric/vpod_topology.cpp PROPERTIES LANGUAGE CXX)
set_target_properties(mori_fabric_helpers PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mori_fabric_helpers PUBLIC ${CMAKE_SOURCE_DIR}/include
                                                     ${CMAKE_SOURCE_DIR})
# sdma_copy.cpp drives ROCr's batch copy directly; hsa_agents.cpp is what it
# shares with UMBP's batch copy inside a node.
find_package(hsa-runtime64 REQUIRED)
target_link_libraries(mori_fabric_helpers PUBLIC hip::host mori_logging
                                                 hsa-runtime64::hsa-runtime64)
target_compile_features(mori_fabric_helpers PUBLIC cxx_std_17)

# Explicit AOT target for the lightweight native L1 server, which does not load
# the Python mori-io JIT. Only building this target compiles a device module.
find_program(_MORI_FABRIC_HIPCC NAMES hipcc HINTS "${ROCM_PATH}/bin")
if(NOT _MORI_FABRIC_HIPCC)
  # Keep ordinary host/library builds usable without hipcc. An explicitly
  # requested kernel build will report the missing compiler.
  set(_MORI_FABRIC_HIPCC hipcc)
endif()
set(_MORI_FABRIC_ARCHES ${GPU_TARGETS})
if(NOT _MORI_FABRIC_ARCHES)
  set(_MORI_FABRIC_ARCHES ${CMAKE_HIP_ARCHITECTURES})
endif()
if(NOT _MORI_FABRIC_ARCHES)
  set(_MORI_FABRIC_ARCHES native)
endif()
list(REMOVE_DUPLICATES _MORI_FABRIC_ARCHES)
set(_MORI_FABRIC_HSACOS "")
get_filename_component(_MORI_FABRIC_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
foreach(_arch IN LISTS _MORI_FABRIC_ARCHES)
  set(_hsaco "${CMAKE_BINARY_DIR}/lib/fabric_copy.${_arch}.hsaco")
  set(_temporary "${_hsaco}.tmp")
  # Emit a device ELF directly; publish it only after successful compilation.
  add_custom_command(
    OUTPUT "${_hsaco}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/lib"
    COMMAND ${CMAKE_COMMAND} -E rm -f "${_hsaco}" "${_temporary}"
    COMMAND
      ${_MORI_FABRIC_HIPCC} --genco --no-gpu-bundle-output
      "--offload-arch=${_arch}" -std=c++17 -O2 -D__HIP_PLATFORM_AMD__
      "-I${_MORI_FABRIC_SOURCE_ROOT}"
      ${CMAKE_CURRENT_SOURCE_DIR}/kernels/fabric_copy.hip -o "${_temporary}"
    COMMAND ${CMAKE_COMMAND} -E rename "${_temporary}" "${_hsaco}"
    DEPENDS kernels/fabric_copy.hip kernels/fabric_copy_abi.hpp
    COMMENT "Compiling direct FABRIC copy kernel for ${_arch}"
    VERBATIM)
  list(APPEND _MORI_FABRIC_HSACOS "${_hsaco}")
endforeach()
add_custom_target(mori_fabric_copy_kernel DEPENDS ${_MORI_FABRIC_HSACOS})

set_source_files_properties(${MORI_IO_SOURCES} PROPERTIES LANGUAGE CXX)
add_library(mori_io SHARED ${MORI_IO_SOURCES})

target_include_directories(mori_io PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_include_directories(mori_io PUBLIC ${CMAKE_SOURCE_DIR})
target_include_directories(
  mori_io PUBLIC ${CMAKE_SOURCE_DIR}/3rdparty/msgpack-c/include)
# libibverbs is loaded at runtime via dlopen; embed the shim (hidden visibility)
# so mori_io's own ibv_* references resolve without linking libibverbs.
target_link_libraries(mori_io mori_application hip::host mori_logging mori_fabric_helpers
                      mori_ibv_shim)
# With BUILD_RAS=OFF, include/mori/ras/ras.hpp compiles every RAS call in engine.cpp away.
if(BUILD_RAS)
  target_link_libraries(mori_io mori_ras)
  if(MORI_RAS_SANITIZE)
    set_property(SOURCE engine.cpp APPEND PROPERTY COMPILE_OPTIONS
                 -fsanitize=${MORI_RAS_SANITIZE} -fno-omit-frame-pointer)
    if(MORI_RAS_SANITIZE STREQUAL "address,undefined")
      set_property(SOURCE engine.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-sanitize-recover=undefined
                   -mllvm -asan-globals=0)
    endif()
  endif()
endif()
if(BUILD_METRICS)
  target_link_libraries(mori_io mori_metrics)
endif()
target_compile_definitions(mori_io PUBLIC MSGPACK_NO_BOOST)
if(ENABLE_IO_FAULT_INJECTION)
  target_sources(mori_io PRIVATE rdma/fault_injector.cpp)
  set_source_files_properties(rdma/fault_injector.cpp PROPERTIES LANGUAGE CXX)
  target_compile_definitions(mori_io PUBLIC MORI_IO_FAULT_INJECTION)
endif()
set_target_properties(
  mori_io
  PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             BUILD_WITH_INSTALL_RPATH TRUE)

# ── libfabric (OFI backend) ─────────────────────────────────────────────────
# Requested via MORI_USE_LIBFABRIC, but never a hard build/runtime dependency.
# libfabric is loaded at runtime via dlopen (see ofi/ofi_shim.cpp), never linked,
# so libmori_io.so carries no DT_NEEDED on libfabric.so. pkg-config is used only
# to locate the headers (include path). If the headers are missing we warn and
# build without the OFI backend. The MORI_USE_LIBFABRIC compile definition (which
# guards the OFI code paths) is only set when the headers are found, so intent
# and availability stay consistent.
if(MORI_USE_LIBFABRIC)
  find_package(PkgConfig)
  if(PkgConfig_FOUND)
    pkg_check_modules(LIBFABRIC libfabric)
  endif()
  if(LIBFABRIC_FOUND)
    message(STATUS "libfabric include: ${LIBFABRIC_INCLUDE_DIRS}")

    # libfabric is dlopen'ed at runtime (see ofi_shim.cpp), not linked. The shim
    # is an object library with hidden visibility so mori_io embeds its own
    # private copy of the forwarded fi_* symbols and never interposes a real
    # libfabric that may also be present in the process.
    add_library(mori_ofi_shim OBJECT ofi/ofi_shim.cpp)
    set_source_files_properties(ofi/ofi_shim.cpp PROPERTIES LANGUAGE CXX)
    target_include_directories(mori_ofi_shim PRIVATE ${CMAKE_SOURCE_DIR}/include
                                                     ${LIBFABRIC_INCLUDE_DIRS})
    target_link_libraries(mori_ofi_shim PRIVATE mori_logging dl)
    target_compile_options(mori_ofi_shim PRIVATE -fvisibility=hidden
                                                 -fvisibility-inlines-hidden)
    set_target_properties(mori_ofi_shim PROPERTIES POSITION_INDEPENDENT_CODE ON)

    target_sources(mori_io PRIVATE ofi/backend_impl.cpp)
    target_include_directories(mori_io PRIVATE ${LIBFABRIC_INCLUDE_DIRS})
    target_link_libraries(mori_io mori_ofi_shim)
    target_compile_definitions(mori_io PUBLIC MORI_USE_LIBFABRIC)
  else()
    message(WARNING
      "MORI_USE_LIBFABRIC=ON but libfabric headers were not found (pkg-config "
      "module 'libfabric' missing); building WITHOUT the OFI backend. Install "
      "libfabric-dev, or pass -DMORI_USE_LIBFABRIC=OFF to silence this.")
  endif()
endif()
