# --------------------------------------------------------------------------
# Tests in this directory compile against the current MasterClient /
# MasterServer / PoolClient / PeerDramAllocator surface (Route* / Batch* /
# event-driven index). They are split into three groups:
#
# * unit        - pure-logic tests (no gRPC / RDMA); always registered as CTest
#   cases.
# * integration - stand up in-process master/peer servers and exercise the gRPC
#   + RDMA data path; registered as CTest cases under the "integration" label so
#   environments without the required transport can skip them via `ctest -LE
#   integration`.
# * bench       - manual micro-benchmarks; built but NOT registered with
#   add_test (never run under a plain `ctest`).
# --------------------------------------------------------------------------

find_library(_TEST_PROTOBUF_LIB NAMES protobuf libprotobuf REQUIRED)
# Manual two-tray UALink validation: every DRAM/HBM combination with the fabric
# as the only transport. Needs fabric-ready GPUs on two trays of one vPOD, so
# it is built but not registered with add_test.
add_executable(umbp_ualink_direct_driver ualink_direct_driver.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(umbp_ualink_direct_driver PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(umbp_ualink_direct_driver PRIVATE umbp_core umbp_common
                      ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB})

add_executable(test_kv_indexer_reporter test_kv_indexer_reporter.cpp)
target_link_libraries(test_kv_indexer_reporter PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_kv_indexer_reporter PRIVATE cxx_std_17)
add_test(NAME umbp_kv_indexer_reporter COMMAND test_kv_indexer_reporter)
# The flavor src/umbp/CMakeLists.txt picks: umbp_common brings that one in, and a
# test linking the other as well would load two copies of gRPC. Its gRPC targets
# are not visible from this directory, hence the second find_package.
find_package(gRPC CONFIG QUIET)
if(TARGET gRPC::grpc++_unsecure)
  set(_TEST_GRPCPP_LIB gRPC::grpc++_unsecure)
elseif(TARGET gRPC::grpc++)
  set(_TEST_GRPCPP_LIB gRPC::grpc++)
elseif(TARGET grpc++)
  set(_TEST_GRPCPP_LIB grpc++)
else()
  find_library(_TEST_GRPCPP_LIB NAMES grpc++ REQUIRED)
endif()

# MasterClient::FlushHeartbeat: immediate wakeup, no-op before start,
# flush-while-in-flight.
add_executable(test_umbp_master_client_flush_heartbeat
               test_master_client_flush_heartbeat.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_master_client_flush_heartbeat PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_master_client_flush_heartbeat
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_master_client_flush_heartbeat
         COMMAND test_umbp_master_client_flush_heartbeat)

# NOTE: the metadata-store / external-KV / SSD-tier suite below registers each
# binary as a single ctest via add_test(NAME ... COMMAND ...) rather than
# gtest_discover_tests(). gtest_discover_tests bakes the build-time cmake's
# version and absolute paths into the generated ctest include files; when the
# suite is later run by the image's (different, and for pip builds already
# deleted) ctest, parsing/running those files fails -- which made this job
# red/flaky. add_test needs no build-time discovery and is independent of the
# cmake version. Per-case granularity is lost (one ctest entry per binary), but
# a failing case still fails its binary's entry.

# MasterClient lifecycle: destructor budget, heartbeat thread shutdown, etc.
add_executable(test_umbp_master_client_lifecycle
               test_master_client_lifecycle.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_master_client_lifecycle PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_master_client_lifecycle
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_master_client_lifecycle
         COMMAND test_umbp_master_client_lifecycle)

# MasterClient AddCounter / SetGauge / Observe buffering + PoolClient byte
# tracking integration.
add_executable(test_umbp_client_metrics test_umbp_client_metrics.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_client_metrics PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_client_metrics PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB}
                                   ${_TEST_GRPCPP_LIB} gtest)
# Registered as two cases from one binary: the buffering suites talk to a mock
# service, while PoolClientLocalByteTracking stands up a real MasterServer and
# belongs to the integration tier below. The default case excludes by name, so a
# newly added suite lands there instead of silently going unrun.
add_test(NAME umbp_client_metrics
         COMMAND test_umbp_client_metrics
                 --gtest_filter=-PoolClientLocalByteTrackingTest.*)
add_test(NAME umbp_client_metrics_pool_bytes
         COMMAND test_umbp_client_metrics
                 --gtest_filter=PoolClientLocalByteTrackingTest.*)

# ScopedRpcTimer / MasterClient RPC latency instrumentation.
add_executable(test_umbp_master_client_rpc_latency
               test_master_client_rpc_latency.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_master_client_rpc_latency PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_master_client_rpc_latency
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_master_client_rpc_latency
         COMMAND test_umbp_master_client_rpc_latency)

# BatchRouteGet columnar response wire-format round-trip (node-table dedup,
# 1-based node_ref, node_ref==0 -> not found, parallel tier/size columns). gRPC
# mock master + real MasterClient; no RDMA.
add_executable(test_umbp_batch_route_get_columnar
               test_batch_route_get_columnar.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_batch_route_get_columnar PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_batch_route_get_columnar
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_batch_route_get_columnar
         COMMAND test_umbp_batch_route_get_columnar)

# Client-tag registration + metrics label injection.
add_executable(test_umbp_tags test_umbp_tags.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_tags PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_tags PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB}
                         ${_TEST_GRPCPP_LIB} gtest_main)
# Split like umbp_client_metrics: RealMasterServerTags needs a live MasterServer
# with a Prometheus port; the other suites run against the store or a mock
# service.
add_test(NAME umbp_tags
         COMMAND test_umbp_tags --gtest_filter=-RealMasterServerTagsTest.*)
add_test(NAME umbp_tags_real_master
         COMMAND test_umbp_tags --gtest_filter=RealMasterServerTagsTest.*)

# --------------------------------------------------------------------------
# Unit tests (pure logic; no gRPC / RDMA).  Linked against umbp_common only.
# --------------------------------------------------------------------------

add_executable(test_umbp_restore_scheduler test_restore_scheduler.cpp)
target_link_libraries(test_umbp_restore_scheduler PRIVATE umbp_common gtest_main)
add_test(NAME umbp_restore_scheduler COMMAND test_umbp_restore_scheduler)
# The scheduler cannot start with every GPU hidden; the restore must be declined.
add_test(NAME umbp_restore_scheduler_no_gpu
         COMMAND test_umbp_restore_scheduler
                 --gtest_filter=RestoreScheduler.DeclinesWhenSchedulerCannotStart)
set_tests_properties(umbp_restore_scheduler_no_gpu
                     PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")

add_executable(test_umbp_types test_types.cpp)
target_link_libraries(test_umbp_types PRIVATE umbp_common gtest_main)
add_test(NAME umbp_types COMMAND test_umbp_types)

add_executable(test_umbp_backend_policy_config test_backend_policy_config.cpp)
target_link_libraries(test_umbp_backend_policy_config PRIVATE umbp_common
                                                              gtest_main)
# The test loads the example policy shipped in configs/ instead of keeping its
# own copy, so the file and the parser cannot drift apart unnoticed.
target_compile_definitions(
  test_umbp_backend_policy_config
  PRIVATE
    UMBP_EXAMPLE_POLICY_PATH="${CMAKE_SOURCE_DIR}/examples/umbp/multi_backend_policy.json"
)
add_test(NAME umbp_backend_policy_config
         COMMAND test_umbp_backend_policy_config)

add_executable(test_umbp_storage_config test_storage_config.cpp)
target_link_libraries(test_umbp_storage_config PRIVATE umbp_common gtest_main)
add_test(NAME umbp_storage_config COMMAND test_umbp_storage_config)

# Versioned workload trace codec, deterministic payloads, synthetic generators,
# and the transport-neutral replay scheduler. These are hermetic unit tests;
# the real PoolClient adapter is covered by the integration smoke below.
add_executable(test_umbp_workload_trace test_umbp_workload_trace.cpp)
add_dependencies(test_umbp_workload_trace umbp_workload_proto)
target_link_libraries(test_umbp_workload_trace PRIVATE umbp_workload_bench
                                                       gtest_main)
add_test(NAME umbp_workload_trace COMMAND test_umbp_workload_trace)

add_executable(test_umbp_workload_runner test_umbp_workload_runner.cpp)
add_dependencies(test_umbp_workload_runner umbp_workload_proto)
target_link_libraries(test_umbp_workload_runner PRIVATE umbp_workload_bench
                                                        gtest_main)
add_test(NAME umbp_workload_runner COMMAND test_umbp_workload_runner)

# env_time helpers are header-only; tests only exercise the parser path. NOTE:
# Production callers cache results in function-local statics that cannot be
# reset mid-process; any multi-value business test must fork.
add_executable(test_umbp_env_time test_env_time.cpp)
target_link_libraries(test_umbp_env_time PRIVATE umbp_common gtest_main)
add_test(NAME umbp_env_time COMMAND test_umbp_env_time)

add_executable(test_umbp_route_get_strategy test_route_get_strategy.cpp)
target_link_libraries(test_umbp_route_get_strategy PRIVATE umbp_common
                                                           gtest_main)
add_test(NAME umbp_route_get_strategy COMMAND test_umbp_route_get_strategy)

add_executable(test_umbp_route_put_strategy test_route_put_strategy.cpp)
target_link_libraries(test_umbp_route_put_strategy PRIVATE umbp_common
                                                           gtest_main)
add_test(NAME umbp_route_put_strategy COMMAND test_umbp_route_put_strategy)

# Master eviction policy plug-in: the default LRU victim selection in isolation,
# given candidates and a per-(node, tier) byte budget.
add_executable(test_umbp_master_evict_strategy test_master_evict_strategy.cpp)
target_link_libraries(test_umbp_master_evict_strategy PRIVATE umbp_common
                                                              gtest_main)
add_test(NAME umbp_master_evict_strategy
         COMMAND test_umbp_master_evict_strategy)

# The master-to-peer eviction chain, which the two tests above and test_peer_pool
# only cover from their own ends: watermark detection, victim selection, and the
# dispatch, wired into a real PeerPool so on_evict offload is driven the way a
# deployed master drives it.  RunOnce() is private, so rounds are driven by
# Start() at the one-second floor rather than called directly.
add_executable(test_umbp_master_eviction_chain test_master_eviction_chain.cpp)
target_link_libraries(test_umbp_master_eviction_chain PRIVATE umbp_common
                                                             GTest::gtest_main)
target_compile_features(test_umbp_master_eviction_chain PRIVATE cxx_std_17)
add_test(NAME umbp_master_eviction_chain
         COMMAND test_umbp_master_eviction_chain)

# PageBitmapAllocator (peer-side per-tier page allocator primitive).
add_executable(test_umbp_page_bitmap_allocator test_page_bitmap_allocator.cpp)
target_link_libraries(test_umbp_page_bitmap_allocator PRIVATE umbp_common
                                                              gtest_main)
add_test(NAME umbp_page_bitmap_allocator
         COMMAND test_umbp_page_bitmap_allocator)

# --------------------------------------------------------------------------
# Integration tests (stand up in-process servers; gRPC + RDMA data path).
# Registered as CTest cases under the "integration" label.
# --------------------------------------------------------------------------

add_executable(test_umbp_cross_node_smoke test_cross_node_smoke.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_cross_node_smoke PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_cross_node_smoke
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_cross_node_smoke COMMAND test_umbp_cross_node_smoke)

add_executable(test_umbp_pool_client_batch_put test_pool_client_batch_put.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_pool_client_batch_put PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_pool_client_batch_put
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_pool_client_batch_put
         COMMAND test_umbp_pool_client_batch_put)

# End-to-end workload replay through a live in-process master, two PoolClients,
# and weighted same-tier backends. This needs the real gRPC + transfer path.
add_executable(test_umbp_tier_benchmark test_umbp_tier_benchmark.cpp)
add_dependencies(test_umbp_tier_benchmark umbp_workload_proto)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_tier_benchmark PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_tier_benchmark
  PRIVATE umbp_core umbp_workload_bench ${_TEST_PROTOBUF_LIB}
          ${_TEST_GRPCPP_LIB} gtest_main)
add_test(NAME umbp_tier_benchmark COMMAND test_umbp_tier_benchmark)

# test_umbp_medium_selection — one medium per node: the UMBPMedium -> TierType
# lowering, the per-medium validation, and (live, 2-node) the registry holding
# exactly one backend plus a cross-node BatchPut onto an SSD-only peer.
add_executable(test_umbp_medium_selection test_medium_selection.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_medium_selection PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_medium_selection
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_medium_selection COMMAND test_umbp_medium_selection)

# test_umbp_local_first — PoolClientConfig::local_first: a fully-local batch
# never contacts the master.  Asserted by STOPPING the master and reading
# anyway, with a local_first=false twin that must fail on the same data.
add_executable(test_umbp_local_first test_local_first.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_local_first PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_local_first
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_local_first COMMAND test_umbp_local_first)

# test_umbp_peer_driven_eviction — a real master and DRAM node in each eviction
# mode: local (default), master_ranked, and master (the master's rounds).
add_executable(test_umbp_peer_driven_eviction test_peer_driven_eviction.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_peer_driven_eviction PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_peer_driven_eviction
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_peer_driven_eviction COMMAND test_umbp_peer_driven_eviction)

# test_umbp_no_master — the distributed client with master_address empty: same
# data plane, no routing/registration/heartbeat, a local miss is final.  No
# master is started in that file, so reaching for one hangs or crashes rather
# than passing quietly.
add_executable(test_umbp_no_master test_no_master.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_no_master PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_no_master
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_no_master COMMAND test_umbp_no_master)

# test_umbp_pool_client_ranges — ranged multi-buffer I/O through PoolClient:
# local range reads/writes against the node's own medium, the remote path via
# the scratch arena, range validation, and GPU caller buffers.
add_executable(test_umbp_pool_client_ranges test_pool_client_ranges.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_pool_client_ranges PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_pool_client_ranges
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_pool_client_ranges COMMAND test_umbp_pool_client_ranges)

# test_umbp_cache_remote_range_fetches — what each cache_remote_range_fetches mode leaves on the
# reading node after a remote ranged read, for whole and partial reads.
add_executable(test_umbp_cache_remote_range_fetches test_cache_remote_range_fetches.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_cache_remote_range_fetches PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_cache_remote_range_fetches PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB}
                                    ${_TEST_GRPCPP_LIB} gtest_main)
add_test(NAME umbp_cache_remote_range_fetches COMMAND test_umbp_cache_remote_range_fetches)

# test_umbp_ssd_ranged_io — ranged multi-buffer I/O on an SSD-medium node
# (doc/design-ssd-ranged-io.md, D0): the capability flag now turning on the
# arena alone, plus local and remote ranged put/get against an SSD-only peer.
add_executable(test_umbp_ssd_ranged_io test_ssd_ranged_io.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_ssd_ranged_io PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_umbp_ssd_ranged_io
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)
add_test(NAME umbp_ssd_ranged_io COMMAND test_umbp_ssd_ranged_io)

# test_umbp_range_map — the object-range -> page-range arithmetic on its own.
# Header-only and node-free, so it is a plain unit test rather than an
# integration one: the shapes that matter (short last page, range ending on the
# object's last byte, one byte past the end) are awkward to reach through a
# live two-node fixture, and a mistake there corrupts a KV block silently
# rather than failing.
add_executable(test_umbp_range_map test_range_map.cpp)
target_link_libraries(test_umbp_range_map PRIVATE umbp_common gtest_main)
add_test(NAME umbp_range_map COMMAND test_umbp_range_map)

set_tests_properties(umbp_cross_node_smoke umbp_pool_client_batch_put
                     umbp_medium_selection umbp_tier_benchmark
                     umbp_client_metrics_pool_bytes umbp_tags_real_master
                     umbp_pool_client_ranges umbp_ssd_ranged_io
                     PROPERTIES
                       LABELS "integration"
                       ENVIRONMENT
                         "MORI_IO_QP_MAX_SEND_WR=1024;MORI_IO_QP_MAX_CQE=4096")

# --------------------------------------------------------------------------
# Benchmarks (manual; built but NOT registered with add_test).
# --------------------------------------------------------------------------

# PoolClient::BatchPut micro-bench (standalone executable, not a CTest target).
# Reports wall_ms / GiB/s; useful for integration regression tracking and NIC
# tuning.
add_executable(bench_umbp_pool_client_batch_put bench_pool_client_batch_put.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(bench_umbp_pool_client_batch_put PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  bench_umbp_pool_client_batch_put
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)

# PoolClient::BatchGet micro-bench (mirror of bench_pool_client_batch_put.cpp).
# Single implementation path; for ablation against an older revision, git
# checkout the previous release commit and re-run the binary built from that
# revision.
add_executable(bench_umbp_pool_client_batch_get bench_pool_client_batch_get.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(bench_umbp_pool_client_batch_get PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  bench_umbp_pool_client_batch_get
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)

# Layer-wise ranged-restore bench: drives BatchGetRanges the way the sglang
# tree connector does (N ranks walking layer groups over the same keys) and
# reports TTFL, wire bytes and repeat-remote alongside latency.  Standalone
# executable, not a CTest target.
add_executable(bench_umbp_pool_client_ranges bench_pool_client_ranges.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(bench_umbp_pool_client_ranges PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  bench_umbp_pool_client_ranges
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)

# Standalone-process ranged wire bench: what a layer-wise restore costs over
# the unix socket, isolated from the GPU end-to-end harness that can only show
# it diluted.  Host only -- no GPU, RDMA or hugepages -- so it runs anywhere.
# Standalone executable; not a CTest target.
add_executable(bench_umbp_standalone_ranged_wire bench_standalone_ranged_wire.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(bench_umbp_standalone_ranged_wire PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  bench_umbp_standalone_ranged_wire
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)

# RoutePut strategy bench: compares batch put / put-then-get performance and
# placement distribution across UMBP_ROUTE_PUT_SELECT_ALGO x
# UMBP_ROUTE_PUT_NODE_AFFINITY under roomy/tight capacity regimes.  Standalone
# executable; not a CTest target.
add_executable(bench_umbp_route_put_strategy bench_route_put_strategy.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(bench_umbp_route_put_strategy PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  bench_umbp_route_put_strategy
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)

# RouteGet strategy bench: per-key Select() loop vs the batched BatchSelect()
# the router now calls once per BatchRouteGet. Pure logic (umbp_common only);
# standalone executable, not a CTest target.
add_executable(bench_umbp_route_strategy bench_route_strategy.cpp)
target_link_libraries(bench_umbp_route_strategy PRIVATE umbp_common)

# ===========================================================================
# Metadata-store / external-KV / SSD-tier suite (migrated from src/umbp/tests).
# These link umbp_common (pure logic). Each binary is registered as a single
# ctest via add_test (see the NOTE above).
# ===========================================================================

# IMasterMetadataStore header self-compile gate: this TU includes only the
# interface header, so building it proves the header is self-contained. No
# add_test — there is nothing to assert at runtime, and the interface's
# polymorphic use is exercised for real by test_in_memory_master_metadata_store,
# which drives every case through IMasterMetadataStore&.
add_library(umbp_master_metadata_store_self_compile OBJECT
            master_metadata_store_self_compile.cpp)
target_link_libraries(umbp_master_metadata_store_self_compile
                      PRIVATE umbp_common)
target_compile_features(umbp_master_metadata_store_self_compile
                        PRIVATE cxx_std_17)

# test_in_memory_master_metadata_store — Phase 2 behavioral suite for the
# InMemoryMasterMetadataStore implementation of IMasterMetadataStore (§6a).
add_executable(test_in_memory_master_metadata_store
               test_in_memory_master_metadata_store.cpp)
target_link_libraries(test_in_memory_master_metadata_store
                      PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_in_memory_master_metadata_store PRIVATE cxx_std_17)
add_test(NAME test_in_memory_master_metadata_store COMMAND test_in_memory_master_metadata_store)

# test_page_backend — PageBackend (formerly PeerDramAllocator), one instance
# == one medium (backend-agnostic refactor Phase 2)
# L1 block pools: slot table, eviction order, cross-pool fetch and the gRPC
# round trip, all over host memory.
add_executable(test_l1_pool test_l1_pool.cpp)
target_link_libraries(test_l1_pool PRIVATE umbp_l1 GTest::gtest_main)
target_compile_features(test_l1_pool PRIVATE cxx_std_17)
add_test(NAME umbp_l1_pool COMMAND test_l1_pool)

# The L1 pools over the UMBP store: what they evict becomes objects of an
# embedded client's DRAM medium and is read back out of it. Host memory
# throughout, so it needs no GPU and no fabric.
add_executable(test_l1_backing_store test_l1_backing_store.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_l1_backing_store PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_l1_backing_store PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB}
                                ${_TEST_GRPCPP_LIB} gtest_main)
add_test(NAME umbp_l1_backing_store COMMAND test_l1_backing_store)

# HipMemoryApi::CopyBatch when the runtime fails under it, on real devices
# (skipped with fewer than two GPUs). The two HIP calls are wrapped at link
# time so the test can make one of them fail.
add_executable(test_l1_hip_copy test_l1_hip_copy.cpp)
target_link_libraries(test_l1_hip_copy PRIVATE umbp_l1 hip::host
                                               GTest::gtest_main)
target_link_options(
  test_l1_hip_copy PRIVATE -Wl,--wrap=hipMemcpyAsync
  -Wl,--wrap=hipStreamCreateWithFlags)
target_compile_features(test_l1_hip_copy PRIVATE cxx_std_17)
add_test(NAME test_l1_hip_copy COMMAND test_l1_hip_copy)

# The direct L1 path: fragmented SDMA batches and the NoCU fallbacks. Its own
# main sets ROCr's B2B mode before HIP initialization.
add_executable(test_l1_hsa_copy test_l1_hsa_copy.cpp)
target_link_libraries(test_l1_hsa_copy PRIVATE umbp_l1 hip::host GTest::gtest)
target_link_options(test_l1_hsa_copy PRIVATE -Wl,--wrap=hipMemcpyAsync)
target_compile_features(test_l1_hsa_copy PRIVATE cxx_std_17)
add_test(NAME test_l1_hsa_copy COMMAND test_l1_hsa_copy)
# Again with the static relay (UMBP_L1_HSA_RELAY): a fetch between two GPUs is shared
# out over the other GPUs' copy engines ("all", skips with fewer than three GPUs) or
# over the destination's own engine as well ("pull").
add_test(NAME test_l1_hsa_copy_relay COMMAND test_l1_hsa_copy)
set_tests_properties(test_l1_hsa_copy_relay PROPERTIES ENVIRONMENT "UMBP_L1_HSA_RELAY=all")
add_test(NAME test_l1_hsa_copy_pull COMMAND test_l1_hsa_copy)
set_tests_properties(test_l1_hsa_copy_pull PROPERTIES ENVIRONMENT "UMBP_L1_HSA_RELAY=pull")

add_executable(test_l1_peer test_l1_peer.cpp)
target_link_libraries(test_l1_peer PRIVATE umbp_l1 GTest::gtest_main)
target_compile_features(test_l1_peer PRIVATE cxx_std_17)
add_test(NAME test_l1_peer COMMAND test_l1_peer)

add_executable(test_l1_peer_rpc test_l1_peer_rpc.cpp)
target_link_libraries(test_l1_peer_rpc PRIVATE umbp_l1 GTest::gtest_main)
target_compile_features(test_l1_peer_rpc PRIVATE cxx_std_17)
add_test(NAME test_l1_peer_rpc COMMAND test_l1_peer_rpc)

add_executable(test_page_backend test_page_backend.cpp)
target_link_libraries(test_page_backend PRIVATE umbp_common
                                                GTest::gtest_main)
target_compile_features(test_page_backend PRIVATE cxx_std_17)
add_test(NAME test_page_backend COMMAND test_page_backend)

# BackendRegistry dispatch and the heartbeat event aggregation MediumBackend
# absorbed from OwnedLocationSource. MockBackend is only the test double.
add_executable(test_backend_registry test_backend_registry.cpp)
target_link_libraries(test_backend_registry PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_backend_registry PRIVATE cxx_std_17)
add_test(NAME test_backend_registry COMMAND test_backend_registry)

# test_peer_pool — implicit default Pool, SingleBackendPolicy compatibility,
# logical key placement, named same-tier backend dispatch, and recovery fallback.
# Registered under the umbp_ prefix so CI's ctest filter picks it up.
add_executable(test_peer_pool test_peer_pool.cpp)
target_link_libraries(test_peer_pool PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_peer_pool PRIVATE cxx_std_17)
add_test(NAME umbp_peer_pool COMMAND test_peer_pool)

# test_transfer_engine — the Phase 6 transfer layer without gRPC or RDMA:
# every engine's planner, LocalCopyEngine's executor and the composite's routing.
# MoriIoEngine's transfers need a fabric: see test_cross_node_smoke.
add_executable(test_transfer_engine test_transfer_engine.cpp)
target_link_libraries(test_transfer_engine PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_transfer_engine PRIVATE cxx_std_17)
add_test(NAME test_transfer_engine COMMAND test_transfer_engine)

# test_local_rdma_copy — UMBP_LOCAL_RDMA_COPY end to end: a registered host buffer and
# a registered GPU buffer copied through the NIC loopback, both ways, bytes checked.
# Needs a GPU and an RDMA NIC; skips without them.
add_executable(test_local_rdma_copy test_local_rdma_copy.cpp)
target_link_libraries(test_local_rdma_copy PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_local_rdma_copy PRIVATE cxx_std_17)
add_test(NAME test_local_rdma_copy COMMAND test_local_rdma_copy)

# test_component_metrics — the observability seam: MetricPublisher's delta /
# gauge / baseline rules, InstrumentedBackend deriving the generic backend
# series from the MediumBackend interface alone (asserted against MockBackend,
# which carries no metrics code — that is the genericity guarantee), and the
# composite transfer engine's per-engine byte/plan accounting.
add_executable(test_component_metrics test_component_metrics.cpp)
target_link_libraries(test_component_metrics PRIVATE umbp_common
                                                     GTest::gtest_main)
target_compile_features(test_component_metrics PRIVATE cxx_std_17)
add_test(NAME test_component_metrics COMMAND test_component_metrics)

# test_prometheus_metric_sink — the masterless end of the same seam: the sink
# that serves a node's own metrics when there is no master to ship them to, and
# the rule deciding whether the standalone server binds a port for it at all.
add_executable(test_prometheus_metric_sink test_prometheus_metric_sink.cpp)
target_link_libraries(test_prometheus_metric_sink PRIVATE umbp_common
                                                          GTest::gtest_main)
target_compile_features(test_prometheus_metric_sink PRIVATE cxx_std_17)
add_test(NAME test_prometheus_metric_sink COMMAND test_prometheus_metric_sink)

# test_activity_summary — the periodic INFO line that replaced the per-key DEBUG
# logs on the offload / load / evict / promote / demote paths. Pure rendering,
# so the deltas, units and the idle case are testable without a pool.
add_executable(test_activity_summary test_activity_summary.cpp)
target_link_libraries(test_activity_summary PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_activity_summary PRIVATE cxx_std_17)
add_test(NAME test_activity_summary COMMAND test_activity_summary)

# test_gds_engine — GdsEngine routing/planning (no GPU) plus a GPU + hipFile
# read round trip (skipped without a device, or on a filesystem that rejects
# O_DIRECT). Built only when the hipfile headers are installed; umbp_common
# already carries the UMBP_ENABLE_GDS definition in that case and dlopen's
# libhipfile itself, so this target links no hipfile library.
if(TARGET hip::hipfile)
  add_executable(test_gds_engine test_gds_engine.cpp)
  target_link_libraries(test_gds_engine PRIVATE umbp_common hip::host GTest::gtest_main)
  target_compile_features(test_gds_engine PRIVATE cxx_std_17)
  add_test(NAME test_gds_engine COMMAND test_gds_engine)
endif()

# test_hbm_backend — the HBM medium and the engine that had to exist for it:
# HbmCopyEngine's selection/planner (no GPU needed) plus real H2D/D2H/D2D bytes
# and a Put/Get round trip against an hipMalloc'd pool (skipped without a GPU).
add_executable(test_hbm_backend test_hbm_backend.cpp)
target_link_libraries(test_hbm_backend PRIVATE umbp_common hip::host
                                               GTest::gtest_main)
target_compile_features(test_hbm_backend PRIVATE cxx_std_17)
add_test(NAME test_hbm_backend COMMAND test_hbm_backend)

# test_hbm_copy_hsa — the SDMA batch copy (UMBP_HBM_COPY_HSA): fragment batches
# over one op's entries, host <-> GPU and GPU <-> GPU, and HbmCopyEngine taking plans
# through it.  Its own main sets the environment ROCr reads at initialisation.
# Skipped without a GPU or without ROCr's batch copy.
add_executable(test_hbm_copy_hsa test_hbm_copy_hsa.cpp)
target_link_libraries(test_hbm_copy_hsa PRIVATE umbp_common hip::host GTest::gtest)
target_compile_features(test_hbm_copy_hsa PRIVATE cxx_std_17)
add_test(NAME test_hbm_copy_hsa COMMAND test_hbm_copy_hsa)
# And with ROCr registering host memory as userptr and not as SVM (HSA_USE_SVM=0,
# which some hosts need and others get from their driver).  The GPU's address of
# a registered host range is then not the host address, and the copy faults the
# GPU if it is given the host one; the host's own setting would hide that.
add_test(NAME test_hbm_copy_hsa_userptr COMMAND test_hbm_copy_hsa)
set_tests_properties(test_hbm_copy_hsa_userptr PROPERTIES ENVIRONMENT "HSA_USE_SVM=0")

# The two engine test binaries above again, with the SDMA batch copy on, so that
# every copy HbmCopyEngine makes between GPUs or to registered host memory goes
# through it where it can.  A run with it off covers the gather path.  The two
# variables are set here and not by the tests because ROCr reads
# HSA_SDMA_LINEAR_B2B once, before the first HIP call.  Fragments under 8 KiB on
# average stay with the gather kernel, so the gather cases still run; the cases
# for the batch copy itself are in test_hbm_copy_hsa and, between two GPUs, here.
add_test(NAME test_transfer_engine_hsa COMMAND test_transfer_engine)
add_test(NAME test_hbm_backend_hsa COMMAND test_hbm_backend)
set_tests_properties(
  test_transfer_engine_hsa test_hbm_backend_hsa
  PROPERTIES ENVIRONMENT "UMBP_HBM_COPY_HSA=1;HSA_SDMA_LINEAR_B2B=1")

# The batch copy with relays (UMBP_HBM_COPY_HSA_RELAY): a batch between two GPUs is
# shared out over the other GPUs' copy engines.  The unit binary again, where the
# relay cases run, and the engine test again, so that every GPU -> GPU copy
# HbmCopyEngine takes through the batch copy goes over relays.  With "all" the relay
# cases skip on a host with fewer than three GPUs.
add_test(NAME test_hbm_copy_hsa_relay COMMAND test_hbm_copy_hsa)
set_tests_properties(test_hbm_copy_hsa_relay PROPERTIES ENVIRONMENT "UMBP_HBM_COPY_HSA_RELAY=all")
add_test(NAME test_transfer_engine_hsa_relay COMMAND test_transfer_engine)
set_tests_properties(
  test_transfer_engine_hsa_relay
  PROPERTIES ENVIRONMENT
             "UMBP_HBM_COPY_HSA=1;HSA_SDMA_LINEAR_B2B=1;UMBP_HBM_COPY_HSA_RELAY=all")
# And with the destination's own engine as the second path (pull), which needs only
# two GPUs.
add_test(NAME test_hbm_copy_hsa_pull COMMAND test_hbm_copy_hsa)
set_tests_properties(test_hbm_copy_hsa_pull PROPERTIES ENVIRONMENT "UMBP_HBM_COPY_HSA_RELAY=pull")
add_test(NAME test_transfer_engine_hsa_pull COMMAND test_transfer_engine)
set_tests_properties(
  test_transfer_engine_hsa_pull
  PROPERTIES ENVIRONMENT
             "UMBP_HBM_COPY_HSA=1;HSA_SDMA_LINEAR_B2B=1;UMBP_HBM_COPY_HSA_RELAY=pull")
# Host -> GPU relays (UMBP_HBM_COPY_HSA_RELAY_H2D): the host -> GPU relay cases run,
# and the engine test again, so that every host -> GPU copy HbmCopyEngine takes
# through the batch copy goes over relays.
add_test(NAME test_hbm_copy_hsa_relay_h2d COMMAND test_hbm_copy_hsa)
set_tests_properties(test_hbm_copy_hsa_relay_h2d PROPERTIES ENVIRONMENT
                                                            "UMBP_HBM_COPY_HSA_RELAY_H2D=all")
add_test(NAME test_transfer_engine_hsa_relay_h2d COMMAND test_transfer_engine)
set_tests_properties(
  test_transfer_engine_hsa_relay_h2d
  PROPERTIES ENVIRONMENT
             "UMBP_HBM_COPY_HSA=1;HSA_SDMA_LINEAR_B2B=1;UMBP_HBM_COPY_HSA_RELAY_H2D=all")

# test_ssd_backend — SSD as a MediumBackend, staged through registered host
# DRAM: Put spills to the tier, Get stages back under a read lease, and the
# staging arena's exhaustion / reaping / eviction interactions.
add_executable(test_ssd_backend test_ssd_backend.cpp)
target_link_libraries(test_ssd_backend PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_ssd_backend PRIVATE cxx_std_17)
add_test(NAME umbp_ssd_backend COMMAND test_ssd_backend)

# test_peer_service_dispatch — PeerServiceServer dispatch through
# BackendRegistry: tier compatibility, named same-tier instances, the
# backend-id-tagged opaque slot_id that makes Commit/Abort unambiguous,
# mixed-backend batch ordering, and resolve/evict fan-out. Drives the real gRPC
# surface, so it needs the generated proto + protobuf.
add_executable(test_peer_service_dispatch test_peer_service_dispatch.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_peer_service_dispatch PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_peer_service_dispatch PRIVATE umbp_common ${_TEST_PROTOBUF_LIB}
                                     GTest::gtest_main)
target_compile_features(test_peer_service_dispatch PRIVATE cxx_std_17)
add_test(NAME test_peer_service_dispatch COMMAND test_peer_service_dispatch)

# test_router_dedup — master-side BatchRoutePut dedup via IMasterMetadataStore
add_executable(test_router_dedup test_router_dedup.cpp)
target_link_libraries(test_router_dedup PRIVATE umbp_common GTest::gtest_main)
target_compile_features(test_router_dedup PRIVATE cxx_std_17)
add_test(NAME test_router_dedup COMMAND test_router_dedup)

# test_peer_ssd_manager — SSD tier ownership (reachable again: SsdBackend is the
# MediumBackend adapter that drives it)
add_executable(test_peer_ssd_manager test_peer_ssd_manager.cpp)
target_link_libraries(test_peer_ssd_manager PRIVATE umbp_common
                                                    GTest::gtest_main)
target_compile_features(test_peer_ssd_manager PRIVATE cxx_std_17)
add_test(NAME test_peer_ssd_manager COMMAND test_peer_ssd_manager)

# test_peer_ssd_single_flight — same-key read coalescing (leader/follower)
add_executable(test_peer_ssd_single_flight test_peer_ssd_single_flight.cpp)
target_link_libraries(test_peer_ssd_single_flight PRIVATE umbp_common
                                                          GTest::gtest_main)
target_compile_features(test_peer_ssd_single_flight PRIVATE cxx_std_17)
add_test(NAME umbp_peer_ssd_single_flight COMMAND test_peer_ssd_single_flight)

# test_peer_ssd_eviction — LRU + watermark eviction + in-flight guard
add_executable(test_peer_ssd_eviction test_peer_ssd_eviction.cpp)
target_link_libraries(test_peer_ssd_eviction PRIVATE umbp_common
                                                     GTest::gtest_main)
target_compile_features(test_peer_ssd_eviction PRIVATE cxx_std_17)
add_test(NAME test_peer_ssd_eviction COMMAND test_peer_ssd_eviction)

# test_cache_remote_admission — cache_remote_fetches admission-gate unit test
# (hermetic; no GPU/RDMA/master).
add_executable(test_cache_remote_admission test_cache_remote_admission.cpp)
target_link_libraries(test_cache_remote_admission PRIVATE umbp_common
                                                          GTest::gtest_main)
target_compile_features(test_cache_remote_admission PRIVATE cxx_std_17)
add_test(NAME test_cache_remote_admission COMMAND test_cache_remote_admission)

# test_standalone_shm_ipc — memfd-backed host allocator registry plus raw UDS
# fd handoff used by standalone-process mode.
add_executable(test_standalone_shm_ipc test_standalone_shm_ipc.cpp)
target_link_libraries(test_standalone_shm_ipc PRIVATE umbp_common
                                                      GTest::gtest_main)
target_compile_features(test_standalone_shm_ipc PRIVATE cxx_std_17)
add_test(NAME test_standalone_shm_ipc COMMAND test_standalone_shm_ipc)

# test_standalone_gem_dmabuf — HIP GEM allocator buffers registered with a real
# umbp_standalone_server through their dma-buf (they have no IPC handle). Skips
# without a GPU and an RDMA NIC whose dma-buf MRs pin memory.
add_executable(test_standalone_gem_dmabuf test_standalone_gem_dmabuf.cpp)
target_link_libraries(test_standalone_gem_dmabuf PRIVATE umbp_common
                                                         GTest::gtest_main)
target_compile_features(test_standalone_gem_dmabuf PRIVATE cxx_std_17)
add_test(NAME test_standalone_gem_dmabuf COMMAND test_standalone_gem_dmabuf)
# The server's RPATH is $ORIGIN (right once installed next to its libraries); in the
# build tree they sit in their own directories, so the test hands it their paths.
set(_GEM_DMABUF_LIBS
    "$<TARGET_FILE_DIR:mori_io>:$<TARGET_FILE_DIR:mori_application>:$<TARGET_FILE_DIR:mori_metrics>")
if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
  string(APPEND _GEM_DMABUF_LIBS ":$ENV{LD_LIBRARY_PATH}")
endif()
set_tests_properties(
  test_standalone_gem_dmabuf
  PROPERTIES
    ENVIRONMENT
    "UMBP_STANDALONE_BIN=$<TARGET_FILE:umbp_standalone_server>;LD_LIBRARY_PATH=${_GEM_DMABUF_LIBS}"
)

# test_batch_resolve_codec — struct-of-arrays BatchResolveKeysResponse wire
# codec (batch_resolve_codec.h): encode/decode round-trip, page flattening, desc
# dedup / omit_descs, malformed-response rejection, and the payload-size win.
# Needs the generated proto (carried by umbp_common) + protobuf.
add_executable(test_batch_resolve_codec test_batch_resolve_codec.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_batch_resolve_codec PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  test_batch_resolve_codec PRIVATE umbp_common ${_TEST_PROTOBUF_LIB}
                                   GTest::gtest_main)
target_compile_features(test_batch_resolve_codec PRIVATE cxx_std_17)
add_test(NAME test_batch_resolve_codec COMMAND test_batch_resolve_codec)
# Multi-client agent KV-event pressure bench: in-process master + N PoolClients
# driving a put -> LLM-gap -> get schedule (--pattern broadcast|rotate),
# comparing baseline / compressed-heartbeat / flush kv-event propagation under
# varying QPS. Reads master per-RPC latency back from the master's own
# Prometheus endpoint (--metrics-port).  Standalone executable; not a CTest
# target.  Heartbeat interval is env-driven (UMBP_HEARTBEAT_TTL_SEC /
# UMBP_HEARTBEAT_INTERVAL_DIVISOR); launch one process per scenario.
add_executable(bench_umbp_kvevent_master_pressure
               bench_kvevent_master_pressure.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(bench_umbp_kvevent_master_pressure PRIVATE
                      -Wl,--no-as-needed)
endif()
target_link_libraries(
  bench_umbp_kvevent_master_pressure
  PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB}
          gtest_main)

# bench_master_metadata_store — store-level microbench isolating the hot-path
# IMasterMetadataStore methods (RouteGet / Exists / Heartbeat) across backends
# (UMBP_METADATA_BACKEND). No gRPC / RDMA; links umbp_common only. Standalone
# executable, not a CTest target.
add_executable(bench_umbp_master_metadata_store bench_master_metadata_store.cpp)
target_link_libraries(bench_umbp_master_metadata_store PRIVATE umbp_common)
target_compile_features(bench_umbp_master_metadata_store PRIVATE cxx_std_17)

# bench_master_metadata_store_extkv — sibling microbench isolating the
# EXTERNAL-KV hot-path IMasterMetadataStore methods (MatchExternalKv /
# RegisterExternalKvIfAlive / UnregisterExternalKv / GetExternalKvHitCounts)
# across backends (UMBP_METADATA_BACKEND). No gRPC / RDMA; links umbp_common
# only. Standalone executable, not a CTest target.
add_executable(bench_umbp_master_metadata_store_extkv
               bench_master_metadata_store_extkv.cpp)
target_link_libraries(bench_umbp_master_metadata_store_extkv PRIVATE umbp_common)
target_compile_features(bench_umbp_master_metadata_store_extkv PRIVATE cxx_std_17)

# test_redis_master_metadata_store — Phase 1 targeted tests for the RESP/Redis
# backend. Built only when the Redis backend is compiled in; the test itself
# skips at runtime when no RESP store is reachable at UMBP_REDIS_URI.
if(USE_REDIS_BACKEND)
  add_executable(test_redis_master_metadata_store
                 test_redis_master_metadata_store.cpp)
  target_link_libraries(test_redis_master_metadata_store
                        PRIVATE umbp_common GTest::gtest_main)
  target_compile_features(test_redis_master_metadata_store PRIVATE cxx_std_17)
  add_test(NAME test_redis_master_metadata_store COMMAND test_redis_master_metadata_store)

  # test_sharded_read — pure unit tests for the block-read fan-out
  # (redis/sharded_read.h) against a fake IRespClient. No live store needed, so
  # it always runs (unlike test_redis_master_metadata_store, which skips without
  # a reachable backend).
  add_executable(test_sharded_read test_sharded_read.cpp)
  target_link_libraries(test_sharded_read PRIVATE umbp_common GTest::gtest_main)
  target_compile_features(test_sharded_read PRIVATE cxx_std_17)
  add_test(NAME test_sharded_read COMMAND test_sharded_read)
endif()

# GDS-vs-staging A/B for SSD reads into device memory.  Run twice, once with
# UMBP_ENABLE_GDS=1, and diff the CSV.  Standalone executable; not a CTest
# target, because it needs a real block-backed --dir to measure anything.
add_executable(bench_umbp_gds_ssd_get bench_gds_ssd_get.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(bench_umbp_gds_ssd_get PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(
  bench_umbp_gds_ssd_get
  PRIVATE umbp_core umbp_common hip::host ${_TEST_PROTOBUF_LIB} ${_TEST_GRPCPP_LIB})

# Virtual storage and modeled transfers through the production control plane; no GPU needed.
add_executable(test_umbp_sim test_sim.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(test_umbp_sim PRIVATE -Wl,--no-as-needed)
endif()
target_link_libraries(test_umbp_sim PRIVATE umbp_core umbp_common ${_TEST_PROTOBUF_LIB}
                                           ${_TEST_GRPCPP_LIB} GTest::gtest_main)
add_test(NAME umbp_sim COMMAND test_umbp_sim)
