# Deploying UMBP: service images and Kubernetes

UMBP runs as two services: one **master** (`umbp_master`, the control plane:
registration, routing, eviction; it holds no data) and N **storage servers**
(`umbp_standalone_server`, each owning one medium's pool on its node and
serving it to local engines and, over RDMA, to the other servers).
`docker/umbp/Dockerfile` builds an image for each, and
`deploy/kubernetes/umbp/` deploys one master and N servers.

## Images

```bash
git submodule update --init 3rdparty/spdlog 3rdparty/msgpack-c
docker build -f docker/Dockerfile.dev -t rocm/mori:ci .            # build stage base
docker build -f docker/umbp/Dockerfile --target umbp-master -t <registry>/mori:umbp-master .
docker build -f docker/umbp/Dockerfile --target umbp-server -t <registry>/mori:umbp-server .
```

The build stage compiles only the two binaries and the three mori libraries
they link (`libmori_io`, `libmori_application`, `libmori_metrics`) on the CI
image. The runtime stage is Ubuntu 24.04 with the ROCm 10.1 runtime
(`amdrocm-runtime10.1`, `amdrocm-amdsmi10.1`), gRPC/protobuf and rdma-core, and
is about 1.7 GB. The ROCm runtime packages are installed at the exact versions
the CI image has, the ones the binaries were built against; if the apt source no
longer has those, the build fails and says so, rather than install a newer patch
release. Both binaries link the HIP runtime, so the master needs the
ROCm libraries even though it never touches a GPU; it needs no device.

| | `umbp-master` | `umbp-server` |
| --- | --- | --- |
| Entrypoint | `umbp_master 0.0.0.0:50051 9091` (arguments: gRPC listen address, metrics port) | `umbp-server-entrypoint.sh` -> `umbp_standalone_server` |
| Ports | 50051 gRPC, 9091 Prometheus `/metrics` | `UMBP_PEER_SERVICE_PORT` (peer gRPC), `UMBP_IO_ENGINE_PORT` (RDMA engine) |
| Devices | none | RDMA (`/dev/infiniband`); no GPU needed (see "RDMA and GPU access") |
| Configuration | `UMBP_HEARTBEAT_TTL_SEC`, `UMBP_MAX_MISSED_HEARTBEATS`, ... | `UMBP_*` variables, see below |

CI (`.github/workflows/ci.yml`, UMBP job) builds both images on the CI image
and runs `docker/umbp/smoke_test.sh`: a master with no device and three
servers, one of them given no GPU, all registered under their own ids, one
unregistered after a stop, one expired by the master after it is killed and
erased once its retention runs out, the one without a GPU still registered,
and one killed and restarted at once registered under a new id.

### Server configuration and identity

A master-backed server needs these ([runtime-env-vars.md](https://github.com/ROCm/mori/blob/main/src/umbp/doc/runtime-env-vars.md) has the rest):

| Variable | Meaning |
| --- | --- |
| `UMBP_MASTER_ADDRESS` | the master, `host:50051` |
| `UMBP_NODE_ID` | the server's identity at the master and to the other servers; must be unique |
| `UMBP_NODE_ADDRESS` | the address other servers dial; must be reachable from all of them |
| `UMBP_IO_ENGINE_HOST` / `UMBP_IO_ENGINE_PORT` | the RDMA engine's listener |
| `UMBP_PEER_SERVICE_PORT` | the peer gRPC service |
| `UMBP_DISTRIBUTED_MEDIUM` | `DRAM`, `HBM` or `SSD`; or `UMBP_BACKEND_POLICY` for a tiered node |
| `UMBP_DISTRIBUTED_DRAM_PAGE_SIZE` | page size; every member of a cluster must agree |
| `UMBP_DRAM_CAPACITY` | pool size for DRAM |

The entrypoint fills in the identity when it is not set, so servers need no
per-server configuration: `UMBP_NODE_ID` is `NODE_NAME` (else `POD_NAME`, else
the hostname) plus a suffix new on every start, such as `node-7-3f9a0c2e` (see
"When a server restarts" for why),
`UMBP_NODE_ADDRESS` from `POD_IP` (else the first address of `hostname -I`),
and `UMBP_IO_ENGINE_HOST` from the node address. It refuses an address no
other server can reach (empty, loopback such as `127.0.0.1` or `localhost`, or
the "any" address `0.0.0.0` / `::`) and exits before starting the server.
`hostname -i` is not used because with the host network it gives `127.0.0.1`
on hosts whose `/etc/hosts` maps the hostname there.
Engines on the same node connect to the server's Unix socket. Its default is
`unix:///run/umbp/standalone/<node id>.grpc.sock`, which changes with the id;
so that an engine pod needs nothing server-specific, the ConfigMap fixes it with
`UMBP_STANDALONE_ADDRESS=unix:///run/umbp/standalone/umbp.grpc.sock`; engines
use that address. The server creates the directory `0700` and the socket
`0600`, so engines must run as the server's user, root: an engine container
running as uid 1000 gets `Permission denied` on connect, as root it connects.

## Kubernetes

```bash
kubectl label node <node> umbp-server=true         # every node that gets a server
kubectl apply -k deploy/kubernetes/umbp            # set the image tags in kustomization.yaml first
```

| Object | |
| --- | --- |
| `Deployment/umbp-master` + `Service/umbp-master` | one master; gRPC 50051 and metrics 9091 inside the cluster. One replica: the metadata store lives in the master's memory |
| `DaemonSet/umbp-server` | one server on every node labelled `umbp-server=true`; labelling or unlabelling a node adds or removes its server |
| `ConfigMap/umbp-server-config` | settings every server shares (master address, medium, capacity, page size, ports) |
| `ionic-host-verbs/` | optional component for AMD Pollara NICs, see below |

Each server registers as its node's name (`NODE_NAME` from `spec.nodeName`)
plus a suffix new on every start, so `mori_umbp_client_*` series and the
master's log name the node. It runs on the host network, so it advertises its node's IP, which is what
servers on other nodes dial; the host ports are why there is one per node.
Engines reach their node's server through the socket in `/run/umbp`, so an
engine pod needs a server on its node: give engine pods the same
`nodeSelector: {umbp-server: "true"}`.

### RDMA and GPU access

The server pod asks for its devices through device-plugin resources, so it
does not need to be privileged:

| Need | How the manifest gets it | Cluster prerequisite |
| --- | --- | --- |
| GPU (`/dev/kfd`, `/dev/dri`) | not requested | none. Without `/dev/kfd` the server's topology has no GPUs, and a DRAM server serves host memory, to its peers over RDMA and to the engines on its node. See below for why a GPU would not help these engines |
| RDMA (`/dev/infiniband`) | `rdma/hca_shared_devices_a: 1` | an RDMA device plugin, such as the [RDMA shared device plugin](https://github.com/Mellanox/k8s-rdma-shared-dev-plugin). Rename the resource to what yours exposes |
| Registering memory for RDMA | `capabilities: add: [IPC_LOCK]` | none. Kubernetes cannot set a pod's `RLIMIT_MEMLOCK`; `IPC_LOCK` lets the server pin its pool regardless (verified with a 64 KiB memlock limit) |
| Node addresses and interfaces | `hostNetwork: true`, `dnsPolicy: ClusterFirstWithHostNet` | none |
| Local engines | the host's `/run/umbp` (hostPath) holds the socket; engine buffers reach the server as file descriptors passed over it, so no shared `/dev/shm` is involved | mount the same `/run/umbp` into the engine pods, run them as root, point them at `UMBP_STANDALONE_ADDRESS` |

**Why the server asks for no GPU.** Requesting one (`amd.com/gpu: 1`, from the
[AMD GPU device plugin](https://github.com/ROCm/k8s-device-plugin)) would have
two limits.

- It takes one GPU from the node's allocatable count. On 8-GPU nodes an
  engine pod that asks for all eight no longer fits beside the server.
- The device plugin gives every pod its own GPUs, numbered from 0. An engine
  that registers GPU memory with the server sends its own device ordinal, and
  the server opens the memory on *its* GPU of that ordinal. Two pods given one
  GPU each both see `device 0`, but different GPUs (checked on an 8-GPU node:
  a container given only `renderD160` sees `device 0 = 0003:00:01.0`, one
  given only `renderD144` sees `device 0 = 0002:00:03.0`). So engines in other
  pods cannot register GPU memory with this server; host-memory buffers carry
  no device ordinal and are unaffected.

Serving GPU memory to engines needs the server to see the engines' GPUs under
the engines' ordinals: for example a server that sees every GPU of the node in
host order (all of `/dev/kfd` and `/dev/dri`, which on Kubernetes means a
privileged pod outside the device plugin) beside engine pods that each own the
whole node, or a server that identifies GPUs by PCI bus id instead of ordinal
(a code change). These manifests do neither, so they give the server no GPU.

**Cluster policy.** `hostNetwork` and `hostPath` are refused under the
`baseline` and `restricted` Pod Security levels, so `namespace.yaml` labels
the namespace `pod-security.kubernetes.io/enforce: privileged`; where
namespace labels are managed elsewhere, exempt the namespace instead. Both
pods set `seccompProfile: RuntimeDefault`: Kubernetes otherwise runs pods
without a seccomp filter unless the kubelet's `seccompDefault` is on, so the
profile would depend on the cluster. The servers were tested under Docker's
default profile, which denies io_uring and the NUMA calls (`mbind`,
`move_pages`; `docker/ci_run.sh`); a runtime's `RuntimeDefault` profile is
expected to do the same. So NUMA binding of the DRAM pool
(`UMBP_DRAM_NUMA_NODE`) and the io_uring SSD driver need `seccompProfile:
Unconfined` (or a profile that allows them); neither was exercised here.

**Selecting the interface.** `MORI_RDMA_DEVICES` (in the ConfigMap) names the
RDMA devices the data path uses, comma-separated as `ibv_devices` lists them
(e.g. `mlx5_0,mlx5_1`); unset, mori uses every active device the pod sees.
Fabrics that need a traffic class set `MORI_RDMA_SL` / `MORI_RDMA_TC` (and
`MORI_IO_SL` / `MORI_IO_TC`) as for any mori job. The address peers dial is
the pod IP, i.e. the node's primary IP; set `UMBP_NODE_ADDRESS` and
`UMBP_IO_ENGINE_HOST` explicitly to use another interface.

**Userspace providers.** The images carry Ubuntu 24.04's rdma-core (providers
for mlx5, bnxt_re, irdma, efa and others). It has no provider for AMD Pollara
(`ionic`) NICs, and that provider has to match the node's driver anyway. For
those nodes enable the `ionic-host-verbs` component, which mounts the node's
`libibverbs.so.1`, `libionic.so.1`, `libibverbs/libionic-rdmav34.so` and
`/etc/libibverbs.d` (read-only, by their stable names). Without it the server
exits at startup with `no active RDMA device on this host`. Pollara firmware
before 1.117.5-a-190 translates only the first 2^18 pages of a memory region
and silently aliases the rest, so the ConfigMap registers the pool in regions
of at most 1 GiB (`UMBP_DRAM_MAX_MR_BYTES`), which is 2^18 pages of 4 KiB; with
hugepages (`UMBP_DRAM_USE_HUGEPAGES=1`) it can be raised.

### Telling registration from a working data path

A registered server is not yet a working one: registration is a gRPC call to
the master, and the data path is RDMA between servers.

- **Registration.** The master logs `Registered node: <id> at <address>`, and
  `mori_umbp_client_count` on its `/metrics` counts the live servers: it drops
  when a server unregisters, and when the reaper expires one that died without
  unregistering (after `UMBP_HEARTBEAT_TTL_SEC` x `UMBP_MAX_MISSED_HEARTBEATS`,
  30 s by default). `mori_umbp_client_capacity_total_bytes{node="<id>"}` shows
  each one's pool. An unregistered server's series go at once; an expired
  one's keep their last value until the master erases the node, see below.
- **Data path.** Put through one server and read the key back through another
  node's server. The read is an RDMA read from the first server, and the
  master counts it under the first server's name in
  `mori_umbp_client_batch_route_get_total{node="<id>"}`. A broken fabric shows
  in the reading server's log as `CQE error` / `transport retry counter
  exceeded`, and the read fails.

### When a server restarts

- **Its engines must reconnect.** An engine's client does not survive its
  node's server restarting: once the server is back, every put and get through
  that client returns failure, without an error. Create a new client after the
  server comes back.
- **It comes back as a new node.** A restarted server holds none of its old
  keys, and each start registers under a new id (the node name plus a new
  suffix). The other servers know a peer by its id: they keep its transport
  identity and buffer descriptors under it and do not notice a new process, so
  a server restarted under the same id cannot be reached by servers that
  talked to it before (their transfers to it fail until they restart
  themselves). Under the same id the master would also refuse it until the old
  record expires (`RegisterSelf failed: node is already alive and cannot be
  re-registered`). A fixed `UMBP_NODE_ID` therefore suits only a server that
  is never restarted on its own.
- **The old id lingers until it expires.** A stopped server unregisters on
  `SIGTERM`; one that died without unregistering (a crash, `kill -9`, the OOM
  killer) stays listed until the master expires it, `UMBP_HEARTBEAT_TTL_SEC` x
  `UMBP_MAX_MISSED_HEARTBEATS` later (30 s by default). Lower the two values in
  `master.yaml` to shorten that window. The master keeps an expired node's
  record, and every metric series labelled with its id, for
  `UMBP_EXPIRED_CLIENT_RETENTION_SEC` more (600 s by default), then erases
  them, so the ids of servers that crashed do not pile up. An unregistered
  server's are dropped at once.

### Hugepages for engine buffers

An engine registers its host KV buffer with the server, which registers it with
the NIC. When the NIC rejects that registration, the server process aborts
(`RegisterRdmaMemoryRegion failed!` then `abort()`), taking every engine on the
node with it. On AMD Pollara NICs this happened for a 16 MiB buffer of 4 KiB
pages, which an engine falls back to when it cannot get hugepages
(`MAP_HUGETLB allocation failed`). Reserve hugepages on the nodes.

## What was verified

Validated on one 8-GPU MI355X node with AMD Pollara NICs (ROCm 10.1), with the
images from `docker/umbp/Dockerfile` run as containers set up the way the
manifests set up pods (host network, `/dev/infiniband`, `IPC_LOCK` under a
64 KiB memlock limit, the `ionic-host-verbs` mounts, identity from `POD_NAME` /
`POD_IP`), except that each server saw every GPU of the node: two servers
registered under their pod names, keys put through one server were read back
byte-identical through the other over RDMA, and scaling to three servers and
back registered and unregistered the third. A server given no GPU device (no
`/dev/kfd`, `/dev/dri`) and the configmap's DRAM-only settings: it registered; 16
keys put through a GPU server were placed on it and read back byte-identical
over RDMA; and an engine on its node put and read back 8 keys in host memory
through its socket.

On two such nodes (a master and one server on the first, one server on the
second, the server containers configured as `server.yaml` and `configmap.yaml`
configure the pod, with no GPU device): both registered under their node names,
2,000 keys put through each server were read back byte-identical through the
other, and a server killed and restarted under a new id was reachable from the
other server again (2,000 of 2,000 each way). Restarted under its old id, it
was refused until the old record expired, and then every transfer between the
two servers failed. The manifests themselves have not yet been applied to a
Kubernetes cluster.
