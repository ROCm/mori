# MORI M2N. The planner is pure host C++: no HIP, CCO or transport dependency,
# so its geometry can later be extracted for UMBP.
add_library(
  mori_m2n_planner STATIC
  planner/layout.cpp planner/region.cpp planner/planner.cpp
  planner/reference_executor.cpp)
set_target_properties(mori_m2n_planner PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mori_m2n_planner PUBLIC ${CMAKE_SOURCE_DIR})
# Region maps are validated by libmori_opt's exact-cover contract.
target_link_libraries(mori_m2n_planner PUBLIC mori_opt)

# The executor's host-only part: each rank's byte streams and the chunk copy loop
# (copy.hpp), which the host tests run as the kernels do.
add_library(mori_m2n_schedule STATIC executor/schedule.cpp)
set_target_properties(mori_m2n_schedule PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(mori_m2n_schedule PUBLIC mori_m2n_planner)

# The executor: staged copies over CCO; same-node pairs over LSA or SDMA, pairs across
# nodes through the NIC (GDA).
set_source_files_properties(executor/executor.cpp PROPERTIES LANGUAGE HIP)
# Plain C++: it reads ccoComm, which HIP translation units cannot see, and hip::device
# would compile every source of mori_m2n as HIP.
add_library(mori_m2n_host STATIC executor/comm_layout.cpp)
set_target_properties(mori_m2n_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mori_m2n_host PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(mori_m2n_host PUBLIC mori_opt PRIVATE mori_application_static hip::host)

add_library(mori_m2n SHARED executor/executor.cpp)
target_include_directories(mori_m2n PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(mori_m2n PUBLIC mori_m2n_schedule mori_cco hip::host hip::device)
# The L2 flush on detach (mori/application/memory/l2_flush.hpp): libmori_cco.so keeps its own
# copy of the application layer local, so take the objects we need from the static archive
# and keep them local too, as mori_cco does.
target_link_libraries(mori_m2n PRIVATE mori_application_static mori_m2n_host)
target_link_options(mori_m2n PRIVATE LINKER:--exclude-libs,ALL)
if(DEFINED GPU_TARGETS)
  set_target_properties(mori_m2n PROPERTIES HIP_ARCHITECTURES "${GPU_TARGETS}")
endif()
# The kernels' GDA provider (CCO_GDA_BUILD_PROVIDER in cco_scale_out.hpp) keys off the
# auto-detected NIC: without this an ionic or BNXT host builds the mlx5 primitives, and the
# first put through the NIC faults.
if(MORI_DEVICE_NIC_DEFINE)
  target_compile_definitions(mori_m2n PRIVATE ${MORI_DEVICE_NIC_DEFINE})
endif()
# Packaged beside libmori_cco.so in the wheel, as the other mori libraries are.
set_target_properties(
  mori_m2n
  PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             BUILD_WITH_INSTALL_RPATH TRUE)
