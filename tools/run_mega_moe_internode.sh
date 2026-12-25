#!/bin/bash
# Run tests/python/cco/test_mega_moe_internode.py on 2 nodes x 8 ranks, from node1
# of a CI internode job. Fails unless both nodes pass.
#
# Usage: run_mega_moe_internode.sh <the test's arguments>
# Reads the internode jobs' env: CT, CONTAINER, SSH_OPTS, NODE1_HOST, NODE2_HOST,
# NODE2_PORT, GITHUB_WORKSPACE; and MEGA_MOE_TIMEOUT, seconds (default 900).
set -euo pipefail

PORT=$((29300 + RANDOM % 600))
command_of() {  # node rank
  echo "$CT exec -e MORI_ENABLE_SDMA=1 $CONTAINER timeout ${MEGA_MOE_TIMEOUT:-900} torchrun" \
    "--nnodes 2 --nproc-per-node 8 --node-rank $1 --master-addr $NODE1_HOST --master-port $PORT" \
    "$GITHUB_WORKSPACE/tests/python/cco/test_mega_moe_internode.py $ARGS"
}

ARGS="$*"
echo "=== mega_moe $ARGS port=$PORT ==="
ssh $SSH_OPTS -p "$NODE2_PORT" "$(whoami)@$NODE2_HOST" "$(command_of 1)" &
NODE2_PID=$!
$(command_of 0)
wait "$NODE2_PID"
