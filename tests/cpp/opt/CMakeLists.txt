# libmori_opt: pure host, no HIP runtime or GPU. Also run under ASan and TSan (a build
# tree with CMAKE_CXX_FLAGS=-fsanitize=...); CI's host job does both.
add_executable(test_opt test_opt.cpp test_opt_topology.cpp)
target_link_libraries(test_opt PRIVATE mori_opt gtest_main pthread)
add_test(NAME opt COMMAND test_opt)
