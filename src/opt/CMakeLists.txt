# libmori_opt: the shared optimization layer's host side (RFC: MORI shared optimization
# infrastructure). Pure host C++ with no HIP, CCO or MORI-IO dependency; discovery and
# execution stay in their components. Static, and built only when a consumer that
# needs it is (M2N so far).
add_library(
  mori_opt STATIC
  stages.cpp
  scheduler/coverage.cpp
  runtime/telemetry.cpp
  topology/snapshot.cpp
  topology/group_view.cpp
  topology/agreement.cpp)
set_target_properties(mori_opt PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mori_opt PUBLIC ${CMAKE_SOURCE_DIR}/include)
