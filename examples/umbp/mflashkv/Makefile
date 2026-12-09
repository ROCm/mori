# Use the transport's own architecture, RDMA provider and final device link flags.
# Invoke from MFlashKV/src/hip with -f /absolute/path/to/this/Makefile.
BRIDGE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
include Makefile
PYTHON ?= python3
BRIDGE := $(BUILD)/mori_mflashkv_hip$(shell $(PYTHON)-config --extension-suffix)
.PHONY: refill-bridge
refill-bridge: $(BRIDGE)
$(BUILD)/refill_bridge.o: $(BRIDGE_DIR)/refill_bridge.cpp | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) $(shell $(PYTHON) -m pybind11 --includes) -c $< -o $@
$(BRIDGE): $(BUILD)/refill_bridge.o $(BUILD)/libmflashkv_hip.a
	$(HIPCC) -shared --hip-link -fgpu-rdc $(addprefix --offload-arch=,$(ARCH)) $(LDFLAGS) $^ $(XIO_LIB) $(XIO_LIBS) $(LDLIBS) -o $@
