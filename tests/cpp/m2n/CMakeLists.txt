# Planner: pure host, no HIP runtime or GPU.
add_executable(test_m2n_planner test_m2n_planner.cpp)
target_link_libraries(test_m2n_planner PRIVATE mori_m2n_planner gtest_main)
add_test(NAME m2n_planner COMMAND test_m2n_planner)
