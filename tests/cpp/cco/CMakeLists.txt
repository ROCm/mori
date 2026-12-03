# tests/cpp/cco — auto-discovered test binaries.
#
# every test_*.cpp in this directory is compiled and registered as a ctest.
# conventions inferred from source content (no per-file cmake plumbing):
#   - source contains __global__       → built as HIP, links hip::host/hip::device
#                                        and respects ${GPU_TARGETS}
#   - source references MORI_WITH_MPI  → when WITH_MPI is on, compiled with
#                                        -DMORI_WITH_MPI and gets a second
#                                        ctest entry running under mpirun
#
# ctest naming:
#   test_<x>.cpp  →  ctest "cco_<x>"  (+ "cco_<x>_mpi" when applicable)
#
# add a new test by dropping a file here. no further cmake changes needed.

# libmori_cco.so is self-contained (absorbs the application layer), so cco tests
# link only mori_cco (+ pthread; HIP/MPI added per-target below).
set(CCO_TEST_COMMON_LIBS mori_cco pthread)
set(CCO_TEST_MPI_RANKS 8)
# These tests wait on real GPU/NIC completions, so a missing or busy device
# makes them block forever rather than fail. Without a cap one such test stalls
# the whole `ctest` run, which is how a hang here hides unrelated failures.
set(CCO_TEST_TIMEOUT_SECONDS 300)

# MPI is a direct dependency of the cco tests (bootstrap + test_multiprocess).
# Previously it came transitively via mori_application; find it here now that the
# tests link only mori_cco.
if(WITH_MPI)
  find_package(MPI REQUIRED)
endif()

# helper: true if `needle` appears anywhere in `src`.
function(_cco_source_contains src needle out_var)
  file(READ "${src}" _content)
  string(FIND "${_content}" "${needle}" _pos)
  if(_pos GREATER -1)
    set(${out_var}
        TRUE
        PARENT_SCOPE)
  else()
    set(${out_var}
        FALSE
        PARENT_SCOPE)
  endif()
endfunction()

function(add_cco_test src)
  get_filename_component(target "${src}" NAME_WE) # e.g. test_gda_put
  string(REGEX REPLACE "^test_" "" short "${target}") # e.g. gda_put

  _cco_source_contains("${src}" "__global__" uses_hip)
  _cco_source_contains("${src}" "MORI_WITH_MPI" uses_mpi)

  add_executable(${target} ${src})
  target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR}/include
                                               ${CMAKE_SOURCE_DIR})
  target_link_libraries(${target} PRIVATE ${CCO_TEST_COMMON_LIBS})

  if(uses_hip)
    set_source_files_properties(${src} PROPERTIES LANGUAGE HIP)
    target_link_libraries(${target} PRIVATE hip::host hip::device)
    if(DEFINED GPU_TARGETS)
      set_target_properties(${target} PROPERTIES HIP_ARCHITECTURES
                                                 "${GPU_TARGETS}")
    endif()
    # Compile-time GDA provider dispatch (CCO_GDA_DISPATCH in cco_scale_out.hpp)
    # keys off the auto-detected NIC; without this a BNXT/ionic host defaults to mlx5.
    if(MORI_DEVICE_NIC_DEFINE)
      target_compile_definitions(${target} PRIVATE ${MORI_DEVICE_NIC_DEFINE})
    endif()
  else()
    set_source_files_properties(${src} PROPERTIES LANGUAGE CXX)
  endif()

  if(uses_mpi AND WITH_MPI)
    target_compile_definitions(${target} PRIVATE MORI_WITH_MPI)
    target_link_libraries(${target} PRIVATE ${MPI_CXX_LIBRARIES})
    target_include_directories(${target} PRIVATE ${MPI_CXX_INCLUDE_DIRS})
  endif()

  set_target_properties(
    ${target}
    PROPERTIES SKIP_BUILD_RPATH FALSE
               BUILD_WITH_INSTALL_RPATH FALSE
               INSTALL_RPATH_USE_LINK_PATH TRUE)

  add_test(NAME cco_${short} COMMAND ${target})
  set_tests_properties(cco_${short} PROPERTIES TIMEOUT
                                               ${CCO_TEST_TIMEOUT_SECONDS})
  if(uses_mpi AND WITH_MPI)
    add_test(
      NAME cco_${short}_mpi
      COMMAND ${MPIEXEC_EXECUTABLE} --allow-run-as-root ${MPIEXEC_NUMPROC_FLAG}
              ${CCO_TEST_MPI_RANKS} $<TARGET_FILE:${target}>)
    set_tests_properties(cco_${short}_mpi
                         PROPERTIES TIMEOUT ${CCO_TEST_TIMEOUT_SECONDS})
  endif()
endfunction()

file(GLOB CCO_TEST_SOURCES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
foreach(_src ${CCO_TEST_SOURCES})
  # SDMA tests use ccoSdma, which only exists when BUILD_CCO_SDMA=ON; skip them
  # otherwise (the header compiles them out, so the binaries would be empty).
  if(NOT BUILD_CCO_SDMA AND _src MATCHES "test_sdma_")
    continue()
  endif()
  # ccoProxy tests need the ccoProxy host engine (BUILD_CCO_PROXY=ON).
  if(NOT BUILD_CCO_PROXY AND _src MATCHES "test_proxy_")
    continue()
  endif()
  add_cco_test("${_src}")
endforeach()

# The C ABI test is plain C and does not link mori_cco: it dlopens
# libmori_cco.so.1 by SONAME, found through the build RPATH.
add_executable(test_c_api test_c_api.c)
set_target_properties(
  test_c_api
  PROPERTIES C_STANDARD 99
             C_STANDARD_REQUIRED ON
             C_EXTENSIONS OFF
             BUILD_RPATH "$<TARGET_FILE_DIR:mori_cco>")
target_include_directories(test_c_api PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test_c_api PRIVATE hip::host ${CMAKE_DL_LIBS} pthread)
add_dependencies(test_c_api mori_cco)
add_test(NAME cco_c_api COMMAND test_c_api 2)
set_tests_properties(cco_c_api PROPERTIES TIMEOUT ${CCO_TEST_TIMEOUT_SECONDS})
