#!/bin/bash
# Run tests/python/cco/test_mega_moe_internode.py on 2 nodes x 8 ranks, from node1
# of a CI internode job. Fails unless both nodes pass.
#
# Usage: run_mega_moe_internode.sh <the test's arguments>
# Reads the internode jobs' env: CT, CONTAINER, SSH_OPTS, NODE1_HOST, NODE2_HOST,
# NODE2_PORT, GITHUB_WORKSPACE; and MEGA_MOE_TIMEOUT, seconds (default 900).
set -euo pipefail

PORT=$((29300 + RANDOM % 600))
ARGS="$*"
NODE2=(ssh $SSH_OPTS -p "$NODE2_PORT" "$(whoami)@$NODE2_HOST")
command_of() {  # node rank
  echo "$CT exec -e MORI_ENABLE_SDMA=1 $CONTAINER timeout ${MEGA_MOE_TIMEOUT:-900} torchrun" \
    "--nnodes 2 --nproc-per-node 8 --node-rank $1 --master-addr $NODE1_HOST --master-port $PORT" \
    "$GITHUB_WORKSPACE/tests/python/cco/test_mega_moe_internode.py $ARGS"
}

echo "=== mega_moe $ARGS port=$PORT ==="
"${NODE2[@]}" "$(command_of 1)" &
NODE2_PID=$!
$(command_of 0) &
NODE1_PID=$!
RC=0
wait -n || RC=1
if [ $RC != 0 ]; then
  # The other node's ranks wait for the failed ones' until the time limit.
  STOP="$CT exec $CONTAINER pkill -f test_mega_moe_internode"
  $STOP || true
  "${NODE2[@]}" "$STOP" || true
fi
wait "$NODE1_PID" || RC=1
wait "$NODE2_PID" || RC=1
[ $RC = 0 ] || sleep 10  # their SDMA queues take seconds to go
exit $RC
