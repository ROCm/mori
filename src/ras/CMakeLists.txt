set(MORI_RAS_SOURCES
    config.cpp
    event_queue.cpp
    heartbeat.cpp
    identity.cpp
    link.cpp
    protocol.cpp
    runtime.cpp)

set_source_files_properties(${MORI_RAS_SOURCES} PROPERTIES LANGUAGE CXX)
# Shared, never static: the runtime is a per-process singleton, so every subsystem library has
# to reach the same copy.
add_library(mori_ras SHARED ${MORI_RAS_SOURCES})

target_include_directories(mori_ras PUBLIC ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR})
target_include_directories(
  mori_ras PUBLIC ${CMAKE_SOURCE_DIR}/3rdparty/msgpack-c/include)
# MORI_ENABLE_RAS switches include/mori/ras/ras.hpp from its no-op stubs to the real API in
# every target that links mori_ras.
target_compile_definitions(mori_ras PUBLIC MORI_ENABLE_RAS MSGPACK_NO_BOOST)
target_link_libraries(mori_ras PUBLIC mori_logging)
target_link_libraries(mori_ras PRIVATE pthread)

set(MORI_RAS_SANITIZE "" CACHE STRING "Host sanitizer for MORI RAS (address,undefined, thread, or memory)")
set_property(CACHE MORI_RAS_SANITIZE PROPERTY STRINGS "" "address,undefined" "thread" "memory")
if(MORI_RAS_SANITIZE)
  if(NOT MORI_RAS_SANITIZE MATCHES "^(address,undefined|thread|memory)$")
    message(FATAL_ERROR "Unsupported MORI_RAS_SANITIZE value: ${MORI_RAS_SANITIZE}")
  endif()
  add_library(mori_ras_sanitizer INTERFACE)
  target_compile_options(mori_ras_sanitizer INTERFACE -fsanitize=${MORI_RAS_SANITIZE}
                         -fno-omit-frame-pointer)
  if(MORI_RAS_SANITIZE STREQUAL "address,undefined")
    # The IO engine and its integration tests use -mllvm -asan-globals=0.
    if(BUILD_IO AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      message(FATAL_ERROR "RAS ASan+UBSan with BUILD_IO=ON requires Clang")
    endif()
    target_compile_options(mori_ras_sanitizer INTERFACE -fno-sanitize-recover=undefined)
  endif()
  target_link_options(mori_ras_sanitizer INTERFACE -fsanitize=${MORI_RAS_SANITIZE})
  if(MORI_RAS_SANITIZE STREQUAL "memory")
    if(BUILD_IO OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      message(FATAL_ERROR "RAS MSan requires Clang and BUILD_IO=OFF")
    endif()
    set(MORI_RAS_MSAN_LIBCXX_ROOT "" CACHE PATH
        "Prefix containing the MemorySanitizer-instrumented libc++ and libc++abi")
    if(NOT EXISTS "${MORI_RAS_MSAN_LIBCXX_ROOT}/include/c++/v1/__config" OR
       NOT EXISTS "${MORI_RAS_MSAN_LIBCXX_ROOT}/lib/libc++.so")
      message(FATAL_ERROR
        "MORI_RAS_SANITIZE=memory requires MORI_RAS_MSAN_LIBCXX_ROOT with "
        "instrumented libc++ headers and lib/libc++.so")
    endif()
    target_compile_options(mori_ras_sanitizer INTERFACE -nostdinc++
                           "-isystem${MORI_RAS_MSAN_LIBCXX_ROOT}/include/c++/v1")
    target_link_options(mori_ras_sanitizer INTERFACE -nostdlib++
                        "-L${MORI_RAS_MSAN_LIBCXX_ROOT}/lib"
                        "-Wl,-rpath,${MORI_RAS_MSAN_LIBCXX_ROOT}/lib")
    target_link_libraries(mori_ras_sanitizer INTERFACE c++)
    # These dependencies are built from source. Instrument their implementation
    # too, where uninstrumented C++ library code would hide poisoned data. Keep
    # this private so unrelated MORI targets don't inherit the RAS-only setting.
    get_target_property(_mori_ras_sanitizer_compile_options mori_ras_sanitizer
                        INTERFACE_COMPILE_OPTIONS)
    target_compile_options(spdlog PRIVATE ${_mori_ras_sanitizer_compile_options})
  endif()
  target_link_libraries(mori_ras PRIVATE mori_ras_sanitizer)
  target_link_options(mori_ras INTERFACE -fsanitize=${MORI_RAS_SANITIZE})
endif()
set_target_properties(
  mori_ras
  PROPERTIES BUILD_RPATH "$ORIGIN"
             INSTALL_RPATH "$ORIGIN"
             BUILD_WITH_INSTALL_RPATH TRUE)
