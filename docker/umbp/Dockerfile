# UMBP service images: the master (umbp_master) and the storage server
# (umbp_standalone_server). Deployment guide: src/umbp/doc/kubernetes-deployment.md.
#
#   docker build -f docker/umbp/Dockerfile --target umbp-master -t mori-umbp-master .
#   docker build -f docker/umbp/Dockerfile --target umbp-server -t mori-umbp-server .
#
# The build stage compiles only the two service binaries and the mori libraries
# they link, on the CI image (docker/Dockerfile.dev, which has the ROCm dev stack
# and gRPC). The runtime stage is a plain Ubuntu with the ROCm *runtime*: both
# binaries link the HIP runtime, the master included, so it is needed even where
# no GPU is used.

# The CI image, built from docker/Dockerfile.dev (ci.yml tags it rocm/mori:ci).
# It must be Ubuntu 24.04 based (the default base is): the runtime stage below
# takes gRPC and protobuf from Ubuntu 24.04, the release the binaries link.
ARG BUILDER_IMAGE=rocm/mori:ci
# The ROCm release (its apt package suffix) the builder image compiled against.
ARG ROCM_APT_VERSION=10.1

# ── build: the two service binaries and the mori libraries they link ──
FROM ${BUILDER_IMAGE} AS build

# Space-separated gfx targets, as in docker/Dockerfile.dev.
ARG GPU_ARCHS="gfx942 gfx950"
ARG ROCM_APT_VERSION
# The exact versions of the ROCm runtime packages the binaries build against
# (the HIP runtime and what it depends on, and amd-smi), for the runtime stage
# to install the same: the apt source's newest patch release may differ.
RUN set -e; mkdir -p /rocm; \
    for p in runtime sysdeps base llvm amdsmi; do \
      pkg="amdrocm-${p}${ROCM_APT_VERSION}"; \
      v="$(dpkg-query -W -f='${Version}' "$pkg")" || \
        { echo "the builder image has no $pkg: set ROCM_APT_VERSION to its ROCm" >&2; exit 1; }; \
      echo "$pkg=$v"; \
    done > /rocm/packages; \
    cat /rocm/packages
COPY . /src/mori
WORKDIR /src/mori
RUN set -ex; \
    for d in spdlog msgpack-c; do \
      if [ -z "$(ls -A 3rdparty/$d 2>/dev/null)" ]; then \
        echo "3rdparty/$d is empty: run 'git submodule update --init' before building" >&2; \
        exit 1; \
      fi; \
    done; \
    mkdir -p 3rdparty/spdk; \
    cmake -G Ninja -S . -B /build \
      -DUSE_ROCM=ON -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS="$(echo ${GPU_ARCHS} | tr ' ' ';')" \
      -DBUILD_UMBP=ON -DUSE_SPDK=OFF -DBUILD_PYBINDS=OFF -DBUILD_TESTS=OFF \
      -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF -DBUILD_RAS=OFF \
      -DBUILD_NETMON=OFF -DBUILD_XGMI_NETMON=OFF; \
    cmake --build /build -j"$(nproc)" --target umbp_master umbp_standalone_server; \
    install -Dm755 -t /out/bin /build/src/umbp/umbp_master /build/src/umbp/umbp_standalone_server \
      docker/umbp/umbp-server-entrypoint.sh; \
    install -Dm755 -t /out/lib /build/src/io/libmori_io.so \
      /build/src/application/libmori_application.so /build/src/metrics/libmori_metrics.so; \
    install -Dm644 LICENSE /out/share/licenses/mori/LICENSE

# ── runtime: Ubuntu 24.04 plus the ROCm runtime ──
# Fixed to 24.04: the package names below (libgrpc++1.51t64, ...) are 24.04's.
FROM ubuntu:24.04 AS runtime

# Same ROCm apt source as docker/Dockerfile.dev, runtime packages only, at the
# versions the build stage found in the builder image.
ARG ROCM_APT_VERSION
ARG ROCM_APT_GPG=https://stable.repo.amd.com/rocm/gpg/packages.gpg
ARG ROCM_APT_LIST="https://stable.repo.amd.com/rocm/core/packages/ubuntu{ubuntu} stable main"

COPY --from=build /rocm/packages /tmp/rocm-packages
RUN set -ex; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates wget gnupg \
      libgrpc++1.51t64 libprotobuf32t64 libnuma1 libdrm2 libdrm-amdgpu1 \
      libibverbs1 ibverbs-providers librdmacm1t64; \
    mkdir -p --mode=0755 /etc/apt/keyrings; \
    wget -qO - "${ROCM_APT_GPG}" | gpg --dearmor > /etc/apt/keyrings/amdrocm.gpg; \
    ubuntu="$(. /etc/os-release && echo "${VERSION_ID}" | tr -d .)"; \
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.gpg] $(echo "${ROCM_APT_LIST}" | sed "s/{ubuntu}/${ubuntu}/g")" \
      > /etc/apt/sources.list.d/amdrocm.list; \
    apt-get update; \
    # amdsmi: dlopen'ed at startup for GPU/NIC topology (not visible to ldd).
    for pv in $(cat /tmp/rocm-packages); do \
      apt-cache show "$pv" > /dev/null 2>&1 || \
        { echo "the ROCm apt source has no $pv, the builder image's version" >&2; exit 1; }; \
    done; \
    apt-get install -y --no-install-recommends $(cat /tmp/rocm-packages); \
    rm /tmp/rocm-packages; \
    apt-get purge -y --auto-remove wget gnupg; \
    rm -rf /var/lib/apt/lists/*; \
    # The /opt/rocm/{lib,bin} alternatives come with the dev metapackage only;
    # the binaries' RPATH and LD_LIBRARY_PATH below name /opt/rocm/lib.
    for d in lib bin; do \
      [ -e "/opt/rocm/$d" ] || ln -s "/opt/rocm/core-${ROCM_APT_VERSION}/$d" "/opt/rocm/$d"; \
    done; \
    # The HIP runtime the binaries link (soname of ROCm 7 and later).
    test -e /opt/rocm/lib/libamdhip64.so.7

COPY --from=build /out/ /opt/umbp/
# info, not the binaries' default (error): registrations and expiries are what
# an operator reads in a service's log.
ENV PATH=/opt/umbp/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/umbp/lib:/opt/rocm/lib \
    MORI_UMBP_LOG_LEVEL=info
# Fails the build, not the first deployment, when a library is missing.
RUN set -ex; for b in umbp_master umbp_standalone_server; do \
      if ldd "/opt/umbp/bin/$b" | grep "not found"; then exit 1; fi; \
    done

# ── umbp-master ──
# gRPC on 50051, Prometheus /metrics on 9091. Arguments replace the
# CMD: <listen host:port> <metrics port>.
FROM runtime AS umbp-master
EXPOSE 50051 9091
ENTRYPOINT ["umbp_master"]
CMD ["0.0.0.0:50051", "9091"]

# ── umbp-server ──
# The storage server, configured through UMBP_* environment variables. The
# entrypoint fills in this replica's identity (see the script).
FROM runtime AS umbp-server
ENTRYPOINT ["umbp-server-entrypoint.sh"]
