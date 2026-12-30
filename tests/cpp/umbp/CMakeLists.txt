# CI runs every test registered below this directory (ctest from
# build/tests/cpp/umbp), whatever its name: add_test() is all a new test needs.
add_subdirectory(local)
if(TARGET umbp_common)
  add_subdirectory(distributed)
endif()

add_executable(test_umbp_server_env test_standalone_server_env.cpp)
target_compile_features(test_umbp_server_env PRIVATE cxx_std_17)
target_include_directories(test_umbp_server_env PRIVATE
  ${CMAKE_SOURCE_DIR}/src/umbp/standalone ${CMAKE_SOURCE_DIR}/src/umbp/include
  ${CMAKE_SOURCE_DIR}/include)
add_test(NAME umbp_server_env COMMAND test_umbp_server_env)
