# Storage-tier unit tests.
#
# These cover umbp_core's tier layer -- the SSD/SPDK/segment backends and the
# host allocator -- which outlived the local client that used to sit on top of
# them: PeerSsdManager builds the distributed SSD medium on exactly these
# classes.  The tests that drove StandaloneClient, LocalStorageManager,
# LocalBlockIndex and DRAMTier went with those types; DRAM is now covered by the
# PageBackend tests under ../distributed.
add_executable(test_umbp_host_mem_allocator test_host_mem_allocator.cpp)
target_link_libraries(test_umbp_host_mem_allocator PRIVATE umbp_core)
add_test(NAME umbp_host_mem_allocator COMMAND test_umbp_host_mem_allocator)

add_executable(test_ssd_tier test_ssd_tier.cpp)
target_link_libraries(test_ssd_tier PRIVATE umbp_core)
add_test(NAME test_ssd_tier COMMAND test_ssd_tier)

add_executable(test_umbp_ssd_tier_ranges test_ssd_tier_ranges.cpp)
target_link_libraries(test_umbp_ssd_tier_ranges PRIVATE umbp_core GTest::gtest_main)
target_compile_features(test_umbp_ssd_tier_ranges PRIVATE cxx_std_17)
add_test(NAME umbp_ssd_tier_ranges COMMAND test_umbp_ssd_tier_ranges)

add_executable(test_umbp_ssd_segment_reclaim test_ssd_segment_reclaim.cpp)
target_link_libraries(test_umbp_ssd_segment_reclaim PRIVATE umbp_core GTest::gtest_main)
target_compile_features(test_umbp_ssd_segment_reclaim PRIVATE cxx_std_17)
add_test(NAME umbp_ssd_segment_reclaim COMMAND test_umbp_ssd_segment_reclaim)

add_executable(test_umbp_offset_allocator test_offset_allocator.cpp)
target_link_libraries(test_umbp_offset_allocator PRIVATE umbp_core GTest::gtest_main)
target_compile_features(test_umbp_offset_allocator PRIVATE cxx_std_17)
add_test(NAME umbp_offset_allocator COMMAND test_umbp_offset_allocator)

add_executable(test_umbp_ssd_offset_allocator_layout test_ssd_offset_allocator_layout.cpp)
target_link_libraries(test_umbp_ssd_offset_allocator_layout PRIVATE umbp_core GTest::gtest_main)
target_compile_features(test_umbp_ssd_offset_allocator_layout PRIVATE cxx_std_17)
add_test(NAME umbp_ssd_offset_allocator_layout COMMAND test_umbp_ssd_offset_allocator_layout)

add_executable(test_segment_crc test_segment_crc.cpp)
target_link_libraries(test_segment_crc PRIVATE umbp_core)
add_test(NAME test_segment_crc COMMAND test_segment_crc)

add_executable(test_sharded_ssd_tier test_sharded_ssd_tier.cpp)
target_link_libraries(test_sharded_ssd_tier PRIVATE umbp_core)
add_test(NAME umbp_sharded_ssd_tier COMMAND test_sharded_ssd_tier)

add_executable(test_ssd_direct_io test_ssd_direct_io.cpp)
target_link_libraries(test_ssd_direct_io PRIVATE umbp_core)
add_test(NAME test_ssd_direct_io COMMAND test_ssd_direct_io)

# SPDK test targets (require SPDK libraries at link time)
if(TARGET spdk_proxy)
  add_executable(test_spdk_env test_spdk_env.cpp)
  target_link_libraries(test_spdk_env PRIVATE umbp_core)

  add_executable(test_spdk_ssd_tier test_spdk_ssd_tier.cpp)
  target_link_libraries(test_spdk_ssd_tier PRIVATE umbp_core)
endif()
