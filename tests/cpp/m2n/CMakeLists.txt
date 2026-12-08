# Planner: pure host, no HIP runtime or GPU.
add_executable(test_m2n_planner test_m2n_planner.cpp)
target_link_libraries(test_m2n_planner PRIVATE mori_m2n_planner gtest_main)
add_test(NAME m2n_planner COMMAND test_m2n_planner)

# Schedules and the chunk copy loop: pure host too.
add_executable(test_m2n_schedule test_m2n_schedule.cpp)
target_link_libraries(test_m2n_schedule PRIVATE mori_m2n_schedule gtest_main)
add_test(NAME m2n_schedule COMMAND test_m2n_schedule)

# Region maps, consumer lists and the CPU oracle, against the executor's streams.
add_executable(test_m2n_region_map test_m2n_region_map.cpp)
target_link_libraries(test_m2n_region_map PRIVATE mori_m2n_schedule gtest_main)
add_test(NAME m2n_region_map COMMAND test_m2n_region_map)

# The executor's one schedule-parameter function.
add_executable(test_m2n_schedule_params test_m2n_schedule_params.cpp)
target_link_libraries(test_m2n_schedule_params PRIVATE mori_m2n_schedule gtest_main)
add_test(NAME m2n_schedule_params COMMAND test_m2n_schedule_params)

# The executor on this node's GPUs, one process per GPU (the CCO test harness).
add_executable(test_m2n_executor test_m2n_executor.cpp)
set_source_files_properties(test_m2n_executor.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(test_m2n_executor PRIVATE ${CMAKE_SOURCE_DIR}
                                                     ${CMAKE_SOURCE_DIR}/include
                                                     ${CMAKE_SOURCE_DIR}/tests/cpp/cco)
target_link_libraries(test_m2n_executor PRIVATE mori_m2n mori_cco pthread hip::host hip::device)
if(DEFINED GPU_TARGETS)
  set_target_properties(test_m2n_executor PROPERTIES HIP_ARCHITECTURES "${GPU_TARGETS}")
endif()

# Attach agreeing on the group view, and refusing ranks that would plan apart.
add_executable(test_m2n_attach test_m2n_attach.cpp)
set_source_files_properties(test_m2n_attach.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(test_m2n_attach PRIVATE ${CMAKE_SOURCE_DIR}
                                                   ${CMAKE_SOURCE_DIR}/include
                                                   ${CMAKE_SOURCE_DIR}/tests/cpp/cco)
target_link_libraries(test_m2n_attach PRIVATE mori_m2n mori_cco pthread hip::host hip::device)
if(DEFINED GPU_TARGETS)
  set_target_properties(test_m2n_attach PROPERTIES HIP_ARCHITECTURES "${GPU_TARGETS}")
endif()

# The executor benchmark: host submit time and GPU time per call, per staging config.
add_executable(bench_m2n_executor bench_m2n_executor.cpp)
set_source_files_properties(bench_m2n_executor.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(bench_m2n_executor PRIVATE ${CMAKE_SOURCE_DIR}
                                                      ${CMAKE_SOURCE_DIR}/include
                                                      ${CMAKE_SOURCE_DIR}/tests/cpp/cco)
target_link_libraries(bench_m2n_executor PRIVATE mori_m2n mori_cco pthread hip::host hip::device)
if(DEFINED GPU_TARGETS)
  set_target_properties(bench_m2n_executor PROPERTIES HIP_ARCHITECTURES "${GPU_TARGETS}")
endif()
