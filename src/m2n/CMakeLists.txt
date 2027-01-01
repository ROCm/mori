# MORI M2N. The planner is pure host C++: no HIP, CCO or transport dependency,
# so its geometry can later be extracted for UMBP.
add_library(
  mori_m2n_planner STATIC
  planner/layout.cpp planner/region.cpp planner/planner.cpp
  planner/reference_executor.cpp)
set_target_properties(mori_m2n_planner PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mori_m2n_planner PUBLIC ${CMAKE_SOURCE_DIR})
