if(WITH_MPI)
  find_package(MPI)
  if(NOT MPI_FOUND)
    message(
      FATAL_ERROR
        "MPI not found, but WITH_MPI=ON (enabled because BUILD_EXAMPLES=ON).\n"
        "Please install MPI (e.g. 'apt install libopenmpi-dev') or disable examples with "
        "'-DBUILD_EXAMPLES=OFF' / 'BUILD_EXAMPLES=OFF pip install .'")
  endif()
endif()
find_package(hsa-runtime64 REQUIRED)

# The hsakmtTargets.cmake of ROCm 7.14 and 10.x leaks its build machine into
# hsakmt::hsakmt's INTERFACE_LINK_LIBRARIES; undone here and after
# find_package(hsakmt) below (both no-ops on 7.2.4, which is clean, and the
# second one on 10.1).
#
# It links the imported target `numa::numa` but never defines it, so
# find_package(hsakmt) would fail at generate time: "The link interface of
# target hsakmt::hsakmt contains: numa::numa but the target was not found."
if(NOT TARGET numa::numa)
  find_library(NUMA_LIBRARY NAMES numa)
  find_path(NUMA_INCLUDE_DIR NAMES numa.h)
  if(NUMA_LIBRARY)
    add_library(numa::numa UNKNOWN IMPORTED)
    set_target_properties(numa::numa PROPERTIES IMPORTED_LOCATION
                                                "${NUMA_LIBRARY}")
    if(NUMA_INCLUDE_DIR)
      set_target_properties(numa::numa PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
                                                  "${NUMA_INCLUDE_DIR}")
    endif()
  else()
    message(FATAL_ERROR "libnuma not found but required by hsakmt::hsakmt. "
                        "Install it (e.g. 'apt install libnuma-dev').")
  endif()
endif()

find_package(hsakmt REQUIRED)

# Same leak: a hardcoded /usr/lib64/libc.so (RPM path, absent on Ubuntu) breaks
# the link of every hsakmt::hsakmt consumer. libc is implicit, so just drop it —
# better than symlinking the RPM path, which would only fix our own images.
get_target_property(MORI_HSAKMT_LINK_LIBS hsakmt::hsakmt
                    INTERFACE_LINK_LIBRARIES)
if(MORI_HSAKMT_LINK_LIBS)
  list(FILTER MORI_HSAKMT_LINK_LIBS EXCLUDE REGEX "^/usr/lib64/libc\\.so$")
  set_target_properties(hsakmt::hsakmt PROPERTIES INTERFACE_LINK_LIBRARIES
                                                  "${MORI_HSAKMT_LINK_LIBS}")
endif()
# find_library(IONIC_LIBRARY NAMES ionic HINTS /lib/x86_64-linux-gnu REQUIRED )

set(MORI_APP_SOURCES bootstrap/socket_bootstrap.cpp
                     bootstrap/local_bootstrap.cpp)

if(WITH_MPI)
  list(PREPEND MORI_APP_SOURCES bootstrap/mpi_bootstrap.cpp)
endif()

list(
  APPEND
  MORI_APP_SOURCES
  transport/rdma/rdma.cpp
  transport/rdma/providers/dv_loader.cpp
  transport/rdma/providers/mlx5/mlx5.cpp
  transport/rdma/providers/mlx5/mlx5_abi_parity.cpp
  transport/rdma/providers/bnxt/bnxt.cpp
  transport/rdma/providers/ionic/ionic.cpp
  transport/rdma/providers/ibverbs/ibverbs.cpp
  transport/tcp/tcp.cpp
  transport/sdma/anvil.cpp
  memory/symmetric_memory.cpp
  memory/hip_gem_allocator.cpp
  memory/va_manager.cpp
  memory/memory_region.cpp
  context/context.cpp
  topology/gpu.cpp
  topology/net.cpp
  topology/node.cpp
  topology/pci.cpp
  topology/system.cpp
  transport/rdma/proxy/proxy_thread.cpp)

# Code objects whose load makes ROCr write back the whole L2 (memory/l2_flush.cpp). Only
# gfx942/gfx950 need one: there uncached VMM memory is L2-cached (MTYPE CC) on its own GPU.
# Both are always built: the kernel is empty, and the flush must not depend on GPU_TARGETS.
set(_MORI_L2_FLUSH_OBJECTS "")
set(_MORI_L2_FLUSH_DEPS "")
if(USE_ROCM)
  find_program(_MORI_L2_FLUSH_HIPCC NAMES hipcc HINTS "${ROCM_PATH}/bin")
  if(NOT _MORI_L2_FLUSH_HIPCC)
    set(_MORI_L2_FLUSH_HIPCC hipcc)
  endif()
  foreach(_arch IN ITEMS gfx942 gfx950)
    set(_object "${CMAKE_CURRENT_BINARY_DIR}/l2_flush.${_arch}.hsaco")
    add_custom_command(
      OUTPUT "${_object}"
      COMMAND ${_MORI_L2_FLUSH_HIPCC} --genco --no-gpu-bundle-output "--offload-arch=${_arch}"
              -O2 ${CMAKE_CURRENT_SOURCE_DIR}/memory/l2_flush_kernel.hip -o "${_object}"
      DEPENDS memory/l2_flush_kernel.hip
      COMMENT "Compiling the L2 flush code object for ${_arch}"
      VERBATIM)
    list(APPEND _MORI_L2_FLUSH_OBJECTS "${_arch}=${_object}")
    list(APPEND _MORI_L2_FLUSH_DEPS "${_object}")
  endforeach()
endif()
set(_MORI_L2_FLUSH_TABLE "${CMAKE_CURRENT_BINARY_DIR}/l2_flush_code_objects.cpp")
add_custom_command(
  OUTPUT "${_MORI_L2_FLUSH_TABLE}"
  COMMAND ${CMAKE_COMMAND} "-DOBJECTS=${_MORI_L2_FLUSH_OBJECTS}" "-DOUT=${_MORI_L2_FLUSH_TABLE}"
          -P ${CMAKE_SOURCE_DIR}/cmake/EmbedCodeObjects.cmake
  DEPENDS ${_MORI_L2_FLUSH_DEPS} ${CMAKE_SOURCE_DIR}/cmake/EmbedCodeObjects.cmake
  COMMENT "Embedding the L2 flush code objects"
  VERBATIM)
list(APPEND MORI_APP_SOURCES memory/l2_flush.cpp "${_MORI_L2_FLUSH_TABLE}")

# libibverbs is loaded at runtime via dlopen (see ibv_shim.cpp), not linked. The
# shim is built as an object library with hidden visibility so every mori shared
# object that touches the verbs API embeds its own private copy and never
# interposes a real libibverbs that may also be present in the process.
add_library(mori_ibv_shim OBJECT transport/rdma/providers/ibverbs/ibv_shim.cpp)
set_source_files_properties(transport/rdma/providers/ibverbs/ibv_shim.cpp
                            PROPERTIES LANGUAGE CXX)
target_include_directories(mori_ibv_shim PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(mori_ibv_shim PRIVATE mori_logging)
target_link_libraries(mori_ibv_shim PRIVATE dl)
target_compile_options(mori_ibv_shim PRIVATE -fvisibility=hidden
                                             -fvisibility-inlines-hidden)
set_target_properties(mori_ibv_shim PROPERTIES POSITION_INDEPENDENT_CODE ON)

set_source_files_properties(${MORI_APP_SOURCES} PROPERTIES LANGUAGE CXX)
find_library(HSA_RUNTIME_LIB hsa-runtime64 HINTS ${ROCM_PATH}/lib /opt/rocm/lib REQUIRED)

# ROCm builds libhsa-runtime64 against its own libdrm in lib/rocm_sysdeps/lib
# (TheRock pip/tarballs, and the 10.x packages), but hsakmt::hsakmt links -ldrm
# -ldrm_amdgpu by name, which finds the distro's libdrm. Unless ROCr's copy is
# already in the global scope, the thunk embedded from libhsakmt.a then binds
# the distro copy, opens a second DRM fd per GPU, and AMDKFD_IOC_ACQUIRE_VM on
# it fails with EBUSY (SetUpKFD). Link the runtime's libdrm instead.
get_filename_component(MORI_HSA_LIBDIR "${HSA_RUNTIME_LIB}" DIRECTORY)
set(MORI_SYSDEPS_LIBDIR "${MORI_HSA_LIBDIR}/rocm_sysdeps/lib")
if(MORI_HSAKMT_SYSDEPS_DRM AND MORI_HSAKMT_LINK_LIBS
   AND EXISTS "${MORI_SYSDEPS_LIBDIR}/libdrm_amdgpu.so")
  set(MORI_HSAKMT_DISTRO_LIBS "${MORI_HSAKMT_LINK_LIBS}")
  list(TRANSFORM MORI_HSAKMT_LINK_LIBS REPLACE "-ldrm>$"
                                               "${MORI_SYSDEPS_LIBDIR}/libdrm.so>")
  list(TRANSFORM MORI_HSAKMT_LINK_LIBS REPLACE "-ldrm_amdgpu>$"
                                               "${MORI_SYSDEPS_LIBDIR}/libdrm_amdgpu.so>")
  if(MORI_HSAKMT_LINK_LIBS STREQUAL MORI_HSAKMT_DISTRO_LIBS)
    message(WARNING "hsakmt::hsakmt names no -ldrm/-ldrm_amdgpu; keeping its libdrm")
  else()
    set_target_properties(hsakmt::hsakmt PROPERTIES INTERFACE_LINK_LIBRARIES
                                                    "${MORI_HSAKMT_LINK_LIBS}")
    set_property(TARGET hsakmt::hsakmt APPEND PROPERTY INTERFACE_LINK_OPTIONS
                                                       "LINKER:-rpath,${MORI_SYSDEPS_LIBDIR}")
    message(STATUS "hsakmt links ROCm's libdrm: ${MORI_SYSDEPS_LIBDIR}")
  endif()
endif()

# Application sources are compiled once (PIC) into an OBJECT library, shared by:
#   * mori_application (SHARED)         — the usual dependency for shmem/io/ops/…
#   * mori_application_static (STATIC)  — absorbed whole into libmori_cco.so so
#                                         cco has no runtime dep on the .so.
# Only the OBJECT library carries the compile-time usage requirements (includes,
# HIP/MPI defs); the two output libraries re-declare the actual link deps.
add_library(mori_application_objs OBJECT ${MORI_APP_SOURCES})
target_include_directories(mori_application_objs PUBLIC ${CMAKE_SOURCE_DIR}/include
                                                        ${CMAKE_SOURCE_DIR})
set_target_properties(mori_application_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(mori_application_objs PUBLIC hip::host dl mori_logging
                                                   ${HSA_RUNTIME_LIB} hsakmt::hsakmt)
if(WITH_MPI)
  target_compile_definitions(mori_application_objs PUBLIC MORI_WITH_MPI)
  target_link_libraries(mori_application_objs PUBLIC MPI::MPI_CXX)
endif()

add_library(mori_application SHARED $<TARGET_OBJECTS:mori_application_objs>)
target_include_directories(mori_application PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_include_directories(mori_application PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(mori_application PUBLIC hip::host dl mori_logging
                                              ${HSA_RUNTIME_LIB} hsakmt::hsakmt)
# Embed the libibverbs dlopen shim (object library, hidden visibility).
target_link_libraries(mori_application PRIVATE mori_ibv_shim)

# Static archive absorbed by mori_cco. Embeds the ibv shim objects (hidden
# visibility) just like the shared lib. Its INTERFACE carries the external deps
# so mori_cco resolves the absorbed code without depending on libmori_application.
add_library(mori_application_static STATIC $<TARGET_OBJECTS:mori_application_objs>
                                           $<TARGET_OBJECTS:mori_ibv_shim>)
target_link_libraries(mori_application_static INTERFACE hip::host dl mori_logging
                                                        ${HSA_RUNTIME_LIB} hsakmt::hsakmt)

if(WITH_MPI)
  target_compile_definitions(mori_application PUBLIC MORI_WITH_MPI)
  target_link_libraries(mori_application PUBLIC MPI::MPI_CXX)
  target_link_libraries(mori_application_static INTERFACE MPI::MPI_CXX)
endif()

set_target_properties(
  mori_application
  PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             BUILD_WITH_INSTALL_RPATH TRUE)
