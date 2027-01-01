find_package(hsa-runtime64 REQUIRED)

add_library(mori_metrics SHARED prometheus_metrics_server.cpp metrics.cpp)

target_include_directories(mori_metrics PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(mori_metrics PUBLIC mori_logging)
# hip::host: the counter blocks device code adds to are mapped / copied with HIP.
target_link_libraries(mori_metrics PRIVATE pthread hip::host
                                           hsa-runtime64::hsa-runtime64)

set_target_properties(
  mori_metrics
  PROPERTIES BUILD_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib"
             BUILD_WITH_INSTALL_RPATH TRUE)
