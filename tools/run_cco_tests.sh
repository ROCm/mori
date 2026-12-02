#!/bin/bash
# Run all CCO unit tests from the build directory.
# Usage: run_all.sh <build_dir> <nranks>
set -u

build_dir=${1:?usage: run_all.sh BUILD_DIR NRANKS}
nranks=${2:?usage: run_all.sh BUILD_DIR NRANKS}

cd "$build_dir"
failed=0
for bin in tests/cpp/cco/test_*; do
  [ -x "$bin" ] || continue
  case "$(basename "$bin")" in
    test_lsa_memcheck|test_gda_barrier|test_gda_counter|test_gda_multi_context|test_gda_signal_ut|test_gda_thread_aggregate|test_gda_put|test_gda_get) continue ;;
    # SDMA tests need MORI_ENABLE_SDMA=1 to build queues (else they self-SKIP);
    # run separately in CI with that env set, so skip them in this default sweep.
    test_sdma_put|test_sdma_get|test_sdma_put_mt|test_sdma_block|test_sdma_edge|test_sdma_signal|test_sdma_warp_issue|test_sdma_put2d|test_sdma_put2d_shapes|test_sdma_wait_broadcast|test_sdma_kick|test_sdma_run_packets|test_sdma_signal_order|test_sdma_place) continue ;;
    # Takes --n_processes/--n_local_devices/--visible_devices instead of a
    # bare positional nranks arg, and (like its SDMA siblings above) needs
    # MORI_ENABLE_SDMA=1 to build queues
    test_sdma_hip_dev_assign)  continue ;;
  esac
  # GDA-FULL tests need intranode cross-rail RDMA (FULL connections). On runners
  # where cross-rail is unavailable they can't pass; skip when
  # MORI_CCO_SKIP_GDA_FULL=1 (set per-runner in CI).
  if [ "${MORI_CCO_SKIP_GDA_FULL:-0}" = "1" ]; then
    case "$(basename "$bin")" in
      test_gda_flush_async|test_gda_modes|test_multiprocess)
        echo "=== $(basename "$bin") — SKIPPED (MORI_CCO_SKIP_GDA_FULL=1) ==="
        continue ;;
    esac
  fi
  echo "=== $(basename "$bin") ==="
  timeout -k 10 120 "./$bin" "$nranks" || failed=1
done
exit $failed
