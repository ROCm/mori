set(MORI_CCO_SOURCES cco_init.cpp cco_c_api.cpp)

add_library(mori_cco SHARED ${MORI_CCO_SOURCES})

# Reported by the C ABI's getVersion (see MORI_VERSION in the top-level CMakeLists.txt).
set_source_files_properties(
  cco_c_api.cpp PROPERTIES COMPILE_DEFINITIONS
                           "MORI_VERSION_STRING=\"${MORI_VERSION}\"")

target_include_directories(mori_cco PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_include_directories(mori_cco PUBLIC ${CMAKE_SOURCE_DIR})

# SDMA compile switch. PUBLIC so anything linking mori_cco and including cco.hpp
# sees the same BUILD_CCO_SDMA value the library was built with (the header
# defaults it to 0). Device code built out of tree (the JIT v2 kernels, the cco
# device bitcode) always passes 1: the SDMA class changes no struct, and a
# library built without it reports no queues.
if(BUILD_CCO_SDMA)
  target_compile_definitions(mori_cco PUBLIC BUILD_CCO_SDMA=1)
else()
  target_compile_definitions(mori_cco PUBLIC BUILD_CCO_SDMA=0)
endif()

# Absorb the application layer statically so libmori_cco.so has NO runtime
# dependency on libmori_application.so: --whole-archive pulls in the full
# archive. --exclude-libs,ALL marks every symbol defined in a static archive
# (mori_application_static, plus the absorbed hsakmt / spdlog / builtins) as
# local. Weak template and inline code instantiated in this target's own objects
# is not covered by that; the version script below hides it. The static
# archive's INTERFACE brings the external link deps (hip/dl/hsa/hsakmt[/mpi]);
# the ibverbs dlopen shim is embedded, so cco links neither
# libmori_application.so nor libibverbs directly.
target_link_libraries(mori_cco PRIVATE
                      -Wl,--whole-archive mori_application_static -Wl,--no-whole-archive)
target_link_options(mori_cco PRIVATE LINKER:--exclude-libs,ALL)

# libmori_cco.so.1, with libmori_cco.so as the link-time name. The SONAME
# changes only when the C ABI major in cco_c.h does. The version script exports
# the C ABI entry and the mori::cco C++ API, and nothing else.
set(MORI_CCO_VERSION_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/mori_cco.map)
set_target_properties(mori_cco PROPERTIES SOVERSION 1 LINK_DEPENDS
                                                     ${MORI_CCO_VERSION_SCRIPT})
target_link_options(mori_cco PRIVATE
                    LINKER:--version-script=${MORI_CCO_VERSION_SCRIPT})

target_link_libraries(mori_cco PUBLIC mori_logging hip::host)

# ccoProxy host engine (gfx942/gfx950 only); MORI_CCO_PROXY marks it built in.
# Without it, cco_proxy_engine_stub.cpp provides the entry points.
set(MORI_CCO_PROXY_BUILT OFF)
if(BUILD_CCO_PROXY)
  set(MORI_CCO_PROXY_HIP_ARCHITECTURES)
  foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
    if(_arch MATCHES "^gfx(942|950)(:|$)")
      list(APPEND MORI_CCO_PROXY_HIP_ARCHITECTURES ${_arch})
    endif()
  endforeach()
  if(NOT MORI_CCO_PROXY_HIP_ARCHITECTURES)
    message(STATUS "ccoProxy: no gfx942/gfx950 in GPU_TARGETS; host engine not built")
    set(BUILD_CCO_PROXY OFF PARENT_SCOPE)
  else()
    set(MORI_CCO_PROXY_SOURCES
        cco_proxy_engine.hip.cpp proxy/device_to_host_queue.cpp
        proxy/mpsc_device_to_host_queue.cpp proxy/host_memory.cpp)
    set_source_files_properties(${MORI_CCO_PROXY_SOURCES} PROPERTIES LANGUAGE HIP)
    add_library(mori_cco_proxy OBJECT ${MORI_CCO_PROXY_SOURCES})
    target_include_directories(mori_cco_proxy PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}
                                                      ${CMAKE_CURRENT_SOURCE_DIR}/proxy)
    # HSA comes with mori_application_static, which mori_cco absorbs.
    target_link_libraries(mori_cco_proxy PRIVATE mori_logging hip::host)
    set_target_properties(
      mori_cco_proxy PROPERTIES HIP_ARCHITECTURES "${MORI_CCO_PROXY_HIP_ARCHITECTURES}"
                                POSITION_INDEPENDENT_CODE ON HIP_STANDARD 17)
    target_sources(mori_cco PRIVATE $<TARGET_OBJECTS:mori_cco_proxy>)
    target_compile_definitions(mori_cco PUBLIC MORI_CCO_PROXY=1)
    set(MORI_CCO_PROXY_BUILT ON)
  endif()
endif()
if(NOT MORI_CCO_PROXY_BUILT)
  target_sources(mori_cco PRIVATE cco_proxy_engine_stub.cpp)
endif()

set_target_properties(
  mori_cco
  PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             BUILD_WITH_INSTALL_RPATH TRUE)
