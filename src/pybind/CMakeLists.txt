# You can set PYTHON_EXECUTABLE via command line:
# -DPYTHON_EXECUTABLE=/path/to/python
if(NOT DEFINED PYTHON_EXECUTABLE)
  # Try to use the same Python that built PyTorch
  execute_process(
    COMMAND python3 -c "import sys; print(sys.executable)"
    OUTPUT_VARIABLE DETECTED_PYTHON
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(DETECTED_PYTHON)
    set(PYTHON_EXECUTABLE ${DETECTED_PYTHON})
    message(STATUS "Auto-detected Python: ${PYTHON_EXECUTABLE}")
  else()
    set(PYTHON_EXECUTABLE "/usr/local/bin/python3.10")
    message(STATUS "Using fallback Python: ${PYTHON_EXECUTABLE}")
  endif()
else()
  message(STATUS "Using manually specified Python: ${PYTHON_EXECUTABLE}")
endif()

set(Python_EXECUTABLE ${PYTHON_EXECUTABLE})
# Development.Module, not Development: the modules never link libpython, and the
# manylinux interpreters the published wheels are built with do not ship one.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

set(PYTHON_INCLUDE_DIRS ${Python_INCLUDE_DIRS})
message(STATUS "Python include dirs: ${PYTHON_INCLUDE_DIRS}")

execute_process(
  COMMAND ${PYTHON_EXECUTABLE} -c
          "import pybind11; print(pybind11.get_include())"
  OUTPUT_VARIABLE PYBIND11_INCLUDE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _pybind11_result)
if(NOT _pybind11_result EQUAL 0)
  message(FATAL_ERROR "Failed to find pybind11 include dir")
endif()
message(STATUS "pybind11 include dir: ${PYBIND11_INCLUDE_DIR}")
# Under pip's build isolation pybind11 sits in a new random /tmp/pip-build-env-*
# on every build; a copy at a fixed path keeps the pybind sources' compile
# commands the same from build to build, so ccache can reuse them.
file(COPY "${PYBIND11_INCLUDE_DIR}/" DESTINATION "${CMAKE_BINARY_DIR}/_pybind11/include")
set(PYBIND11_INCLUDE_DIR "${CMAKE_BINARY_DIR}/_pybind11/include")

# What every pybind module here shares. The rpath lets it find libmori_*.so beside it.
function(mori_pybind_module tgt)
  target_include_directories(${tgt} PUBLIC ${PYTHON_INCLUDE_DIRS} ${PYBIND11_INCLUDE_DIR})
  target_link_directories(${tgt} PRIVATE ${ROCM_PATH}/lib)
  target_link_libraries(${tgt} hip::host)
  set_target_properties(
    ${tgt}
    PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
               INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
               BUILD_WITH_INSTALL_RPATH TRUE)
endfunction()

set(MORI_PYBIND_SOURCES mori.cpp pybind_ops.cpp pybind_shmem.cpp pybind_io.cpp)
if(BUILD_COLLECTIVE)
  list(APPEND MORI_PYBIND_SOURCES pybind_ccl.cpp)
endif()
add_library(mori_pybinds SHARED ${MORI_PYBIND_SOURCES})

if(ENABLE_PROFILER)
  target_sources(mori_pybinds PRIVATE ${PROFILER_OUTPUT_PYBIND})
  add_dependencies(mori_pybinds generate_profiler_bindings)
endif()

mori_pybind_module(mori_pybinds)
target_include_directories(mori_pybinds PUBLIC ${CMAKE_BINARY_DIR}/generated/include)
target_link_libraries(mori_pybinds mori_ops mori_shmem mori_io)
if(BUILD_COLLECTIVE)
  target_link_libraries(mori_pybinds mori_collective)
  target_compile_definitions(mori_pybinds PRIVATE MORI_BUILD_COLLECTIVE)
endif()

# UMBP is its own module: it links gRPC/Protobuf, which importing mori.ops/io/shmem
# must not require. mori.cpp loads it on first access to a name it lacks.
if(BUILD_UMBP)
  add_library(mori_umbp_pybinds SHARED mori_umbp.cpp pybind_umbp.cpp)
  mori_pybind_module(mori_umbp_pybinds)
  target_link_libraries(mori_umbp_pybinds umbp_core umbp_common mori_io)
  target_compile_definitions(mori_umbp_pybinds PRIVATE MORI_BUILD_UMBP)
endif()

# M2N (RFC #952) is its own module: experimental, and torch-free like libmori_m2n.
if(BUILD_M2N)
  add_library(mori_m2n_pybinds SHARED pybind_m2n.cpp)
  set_source_files_properties(pybind_m2n.cpp PROPERTIES LANGUAGE HIP)
  mori_pybind_module(mori_m2n_pybinds)
  target_link_libraries(mori_m2n_pybinds mori_m2n)
  if(DEFINED GPU_TARGETS)
    set_target_properties(mori_m2n_pybinds PROPERTIES HIP_ARCHITECTURES "${GPU_TARGETS}")
  endif()
endif()

if(BUILD_XLA_FFI_OPS)
  target_sources(mori_pybinds PRIVATE pybind_xla_ffi_ops.cpp)

  if(NOT XLA_FFI_INCLUDE_DIR AND DEFINED ENV{XLA_FFI_INCLUDE_DIR})
    set(XLA_FFI_INCLUDE_DIR "$ENV{XLA_FFI_INCLUDE_DIR}")
  endif()

  if(NOT XLA_FFI_INCLUDE_DIR)
    execute_process(
      COMMAND ${PYTHON_EXECUTABLE} -c
              "from jax import ffi; print(ffi.include_dir())"
      OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _jax_ffi_result)
    if(NOT _jax_ffi_result EQUAL 0 OR NOT XLA_FFI_INCLUDE_DIR)
      message(
        FATAL_ERROR
          "BUILD_XLA_FFI_OPS=ON: could not resolve XLA FFI headers. Install jax "
          "(providing jax.ffi.include_dir()) or set -DXLA_FFI_INCLUDE_DIR=<path>.")
    endif()
  endif()

  message(STATUS "XLA FFI include dir: ${XLA_FFI_INCLUDE_DIR}")
  if(NOT EXISTS "${XLA_FFI_INCLUDE_DIR}/xla/ffi/api/ffi.h")
    message(FATAL_ERROR "XLA_FFI_INCLUDE_DIR='${XLA_FFI_INCLUDE_DIR}' does not contain xla/ffi/api/ffi.h")
  endif()
  target_include_directories(mori_pybinds PRIVATE ${XLA_FFI_INCLUDE_DIR})
endif()
