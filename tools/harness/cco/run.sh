#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# run.sh [--timeout SEC] [--expect N] [--log FILE] -- COMMAND [ARGS...]
#
# One benchmark run that cannot pass by accident. COMMAND runs in its own
# process group with stdout and stderr in FILE. On timeout or signal, give the
# launcher up to 35 s after SIGTERM, then kill any tagged ranks still running.
# It passes only when COMMAND exits 0, produced exactly N
# results (default: at least one) in any of mori's formats, and none failed
# (results.py: RESULT_JSON lines, the EP bench's JSON table, or the perf records
# a bench writes to MORI_PERF_OUT, which is set to FILE.perf.jsonl).
#
# Prints one line and exits 0 only on a pass:
#   RUN ok results=N log=FILE
#   RUN FAIL <reason> log=FILE
set -u

timeout=1800 expect="" log=""
while [ $# -gt 0 ]; do
  case $1 in
    --timeout) timeout=$2; shift 2 ;;
    --expect) expect=$2; shift 2 ;;
    --log) log=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "run.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
[ $# -gt 0 ] || { sed -n '24,37p' "$0"; exit 2; }
[ -n "$log" ] || log=$(mktemp "${TMPDIR:-/tmp}/run.XXXXXX.log")
mkdir -p "$(dirname "$log")"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
perf="$log.perf.jsonl"
rm -f "$perf"
export MORI_PERF_OUT="$perf"

# setsid: the command leads a new process group, so its pid is the group id.
run_id="$$-$RANDOM-$RANDOM"
MORI_RUN_ID="$run_id" setsid "$@" >"$log" 2>&1 </dev/null &
pid=$!
pgid=$pid
marked() { grep -lzFx -- "MORI_RUN_ID=$run_id" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3; }
cleanup() {
  kill -KILL -- "-$pgid" 2>/dev/null
  for worker in $(marked); do kill -KILL "$worker" 2>/dev/null; done
}
stop() {
  trap '' INT TERM
  kill -TERM -- "-$pgid" 2>/dev/null
  for _ in $(seq 35); do [[ -z "$(marked)" ]] && break; sleep 1; done
  cleanup
}
trap 'stop; exit 130' INT TERM

deadline=$((SECONDS + timeout))
while kill -0 "$pid" 2>/dev/null && [ $SECONDS -lt $deadline ]; do sleep 1; done
timed_out=0
if kill -0 "$pid" 2>/dev/null; then
  timed_out=1
  stop
fi
wait "$pid" 2>/dev/null
rc=$?
# whatever the leader left behind in its group goes too
cleanup

read -r n bad < <(python3 "$here/results.py" "$log" --perf "$perf" --count)
fail() { echo "RUN FAIL $1 log=$log"; exit 1; }
[ $timed_out = 0 ] || fail "timeout after ${timeout}s"
[ "$rc" = 0 ] || fail "exit $rc"
[ "${n:-0}" -gt 0 ] || fail "no results"
[ -z "$expect" ] || [ "$n" = "$expect" ] || fail "$n results, expected $expect"
[ "${bad:-0}" = 0 ] || fail "$bad result(s) failed"
echo "RUN ok results=$n log=$log"
