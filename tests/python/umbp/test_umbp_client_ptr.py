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
import ctypes
import gc
import json
import weakref

import pytest

umbp = pytest.importorskip("mori.umbp")

UMBPClient = getattr(umbp, "UMBPClient", None)
UMBPConfig = getattr(umbp, "UMBPConfig", None)
if UMBPClient is None or UMBPConfig is None:
    pytest.skip(
        "mori.umbp was built without UMBPClient bindings", allow_module_level=True
    )


class MockPageFirstKVCache:
    """Small page-first K/V buffer used to exercise MORI pointer APIs."""

    def __init__(self, num_pages=4, page_size=1, element_size=1024):
        self.page_size = page_size
        self.element_size = element_size

        total_bytes = num_pages * 2 * element_size
        self._buffer = (ctypes.c_ubyte * total_bytes)()
        self._buffer_ptr = ctypes.addressof(self._buffer)

    def get_page_buffer_meta(self, indices):
        ptr_list = []
        pages = list(range(0, len(indices), self.page_size))

        for page_start in pages:
            page_idx = indices[page_start]
            k_ptr = self._buffer_ptr + page_idx * 2 * self.element_size
            v_ptr = k_ptr + self.element_size
            ptr_list.append(k_ptr)
            ptr_list.append(v_ptr)

        return ptr_list, [self.element_size] * len(ptr_list)

    def fill_page(self, page_idx, k_val, v_val):
        k_offset = page_idx * 2 * self.element_size
        v_offset = k_offset + self.element_size
        ctypes.memset(self._buffer_ptr + k_offset, k_val, self.element_size)
        ctypes.memset(self._buffer_ptr + v_offset, v_val, self.element_size)

    def read_page_k(self, page_idx):
        k_offset = page_idx * 2 * self.element_size
        return bytes(ctypes.string_at(self._buffer_ptr + k_offset, self.element_size))

    def read_page_v(self, page_idx):
        v_offset = page_idx * 2 * self.element_size + self.element_size
        return bytes(ctypes.string_at(self._buffer_ptr + v_offset, self.element_size))


def _make_client(*, kv_indexer=None, ssd_dir=None, serve_ssd=False):
    config = UMBPConfig()
    config.kv_indexer = kv_indexer
    config.dram.capacity_bytes = 4 * 1024 * 1024
    config.ssd.enabled = ssd_dir is not None
    if ssd_dir is not None:
        # Keep clear() confined to the test directory even if the environment selects SPDK.
        config.ssd.ssd_backend = "file"
        config.ssd.storage_dir = str(ssd_dir)
        config.ssd.capacity_bytes = 16 * 1024 * 1024
        config.ssd.segment_size_bytes = 4 * 1024 * 1024
        config.ssd.io.backend = umbp.UMBPIoBackend.Posix
        config.ssd.direct_io = False
    if serve_ssd:
        dist = umbp.UMBPDistributedConfig()
        dist.medium = umbp.UMBPMedium.SSD
        config.distributed = dist
    return UMBPClient(config)


def _expanded_keys(keys):
    return [f"{key}_{part}" for key in keys for part in ("k", "v")]


def test_put_from_ptr_get_into_ptr_round_trip():
    client = _make_client()
    data = (ctypes.c_ubyte * 256)(*([ord("Z")] * 256))
    out = (ctypes.c_ubyte * 256)()

    assert client.put_from_ptr("legacy_key", ctypes.addressof(data), len(data))
    assert client.exists("legacy_key")
    assert client.get_into_ptr("legacy_key", ctypes.addressof(out), len(out))
    assert bytes(out) == bytes(data)

    assert client.clear()


def test_indexer_callback_preserves_write_apis():
    parent, calls = 42, []

    def metadata(keys):
        calls.append(keys)
        return [umbp.KvBlockMetadata(42, parent, 16, {1: ["key"]})]

    client = _make_client(
        kv_indexer=umbp.KvIndexerConfig(
            "127.0.0.1:1", "shared", metadata_provider=metadata, timeout_ms=10
        )
    )
    data = ctypes.create_string_buffer(b"value")
    ptr, size = ctypes.addressof(data), len(data)
    with pytest.raises(ValueError, match="cycle"):
        client.put_from_ptr("key", ptr, size)
    assert not client.exists("key")
    parent = None
    # An unavailable Indexer must not fail storage writes.
    assert client.put_from_ptr("key", ptr, size)
    assert client.batch_put_from_ptr(["key"], [ptr], [size]) == [True]
    assert client.batch_put_from_ptr_with_depth(["key"], [ptr], [size], [0]) == [True]
    assert client.batch_put_ranges_from_ptr(
        ["key"], [size], [[ptr]], [[size]], [[0]]
    ) == [True]
    assert calls == [["key"]] * 5


def test_bound_metadata_provider_does_not_retain_client_owner():
    class Adapter:
        def __init__(self):
            self.client = _make_client(
                kv_indexer=umbp.KvIndexerConfig(
                    "127.0.0.1:1",
                    "shared",
                    self.metadata,
                    timeout_ms=10,
                )
            )

        def metadata(self, keys):
            return [umbp.KvBlockMetadata(42, None, 16, {1: keys})]

    adapter = Adapter()
    client, ref = adapter.client, weakref.ref(adapter)
    del adapter
    gc.collect()
    assert ref() is None
    data = ctypes.create_string_buffer(b"value")
    with pytest.raises(RuntimeError, match="owner was released"):
        client.put_from_ptr("key", ctypes.addressof(data), len(data))


def test_batch_put_get_ranges_round_trip_and_shape_failure():
    client = _make_client()
    a = (ctypes.c_ubyte * 4)(*b"AAAA")
    b = (ctypes.c_ubyte * 4)(*b"BBBB")
    c = (ctypes.c_ubyte * 4)(*b"CCCC")

    assert client.batch_put_ranges_from_ptr(
        ["range_key"],
        [12],
        [[ctypes.addressof(b), ctypes.addressof(c), ctypes.addressof(a)]],
        [[4, 4, 4]],
        [[4, 8, 0]],
    ) == [True]
    assert client.exists("range_key")

    prefix = (ctypes.c_ubyte * 4)()
    suffix = (ctypes.c_ubyte * 4)()
    assert client.batch_get_ranges_into_ptr(
        ["range_key"],
        [[ctypes.addressof(suffix), ctypes.addressof(prefix)]],
        [[4, 4]],
        [[8, 0]],
    ) == [True]
    assert bytes(prefix) == b"AAAA"
    assert bytes(suffix) == b"CCCC"

    # A ragged inner vector is a whole-call shape error.
    assert client.batch_get_ranges_into_ptr(
        ["range_key", "missing"],
        [[ctypes.addressof(prefix)], [ctypes.addressof(suffix)]],
        [[4, 4], [4]],
        [[0], [0]],
    ) == [False, False]
    assert client.clear()


def test_batch_get_ranges_into_ptr_numpy():
    np = pytest.importorskip("numpy")
    client = _make_client()
    objects = [
        ctypes.create_string_buffer(data, 8) for data in (b"01234567", b"ABCDEFGH")
    ]
    sources = [ctypes.addressof(obj) for obj in objects]
    assert client.batch_put_from_ptr(["a", "b"], sources, [8, 8]) == [True, True]

    keys = ["a", "missing", "b"]
    out = np.empty((3, 10), dtype=np.uint8)
    ptrs = np.array([[row.ctypes.data, row.ctypes.data + 5] for row in out], np.uint64)
    sizes = np.array([[3, 2], [1, 1], [2, 4]], np.uint64)
    offsets = np.array([[5, 0], [0, 1], [0, 4]], np.uint64)

    # Broadcast each table independently. Guards expose excess writes and misses.
    for dst, lengths, starts, expected_b in (
        (ptrs, sizes[0], offsets[0], b"FGH..AB..."),
        (ptrs, sizes[0], offsets, b"ABC..EF..."),
        (ptrs, sizes, offsets[0], b"FG...ABCD."),
        (ptrs, sizes, offsets, b"AB...EFGH."),
        (ptrs.tolist(), sizes.tolist(), offsets.tolist(), b"AB...EFGH."),
        (ptrs, sizes.tolist(), offsets.tolist(), b"AB...EFGH."),
    ):
        out.fill(ord("."))
        assert client.batch_get_ranges_into_ptr(
            keys=keys, ptrs=dst, sizes=lengths, src_offsets=starts
        ) == [True, False, True]
        assert [row.tobytes() for row in out] == [b"567..01...", b"." * 10, expected_b]

    empty = np.empty((0, 2), dtype=np.uint64)
    assert client.batch_get_ranges_into_ptr([], empty, sizes[0], offsets[0]) == []
    no_ranges = np.empty((len(keys), 0), dtype=np.uint64)
    assert client.batch_get_ranges_into_ptr(keys, no_ranges, no_ranges, no_ranges) == [
        False
    ] * len(keys)

    out.fill(ord("."))
    for i, array in enumerate((ptrs, sizes, offsets)):
        args = [ptrs, sizes, offsets]
        args[i] = array.astype(np.int64)
        with pytest.raises(TypeError, match="uint64"):
            client.batch_get_ranges_into_ptr(keys, *args)
        args[i] = np.asfortranarray(array)
        with pytest.raises(ValueError, match="C-contiguous"):
            client.batch_get_ranges_into_ptr(keys, *args)
        # Preserve all values while moving only the metadata one byte off alignment.
        raw = bytearray(b"!" + array.tobytes())
        args[i] = np.frombuffer(raw, np.uint64, offset=1).reshape(array.shape)
        assert args[i].flags.c_contiguous and not args[i].flags.aligned
        with pytest.raises(ValueError, match="align"):
            client.batch_get_ranges_into_ptr(keys, *args)

    for bad in (
        (keys[:2], ptrs, sizes, offsets),
        (keys, ptrs[0], sizes, offsets),
        (keys, ptrs, sizes[0, :1], offsets),
        (keys, ptrs, sizes, offsets[:2]),
    ):
        with pytest.raises(ValueError, match="shape"):
            client.batch_get_ranges_into_ptr(*bad)
    assert np.all(out == ord("."))
    assert client.clear()


@pytest.fixture(params=["dram", "ssd-enabled", "ssd"])
def page_client(tmp_path, request):
    # Enabling SSD alone keeps the implicit DRAM backend.
    serve_ssd = request.param == "ssd"
    client = _make_client(
        ssd_dir=None if request.param == "dram" else tmp_path / "ssd",
        serve_ssd=serve_ssd,
    )
    state = json.loads(client.get_pool_rules_state())
    (backend,) = state["eviction_watermarks"].values()
    assert backend["tier"] == ("SSD" if serve_ssd else "DRAM")
    return client


def test_batch_put_get_multiple_page_components(page_client):
    mem_pool = MockPageFirstKVCache(num_pages=4, page_size=1, element_size=256)

    for page_idx in range(4):
        mem_pool.fill_page(page_idx, ord("A") + page_idx, ord("a") + page_idx)

    keys = _expanded_keys([f"hash_{i}" for i in range(4)])
    ptrs, sizes = mem_pool.get_page_buffer_meta([0, 1, 2, 3])
    assert page_client.batch_put_from_ptr(keys, ptrs, sizes) == [True] * len(keys)

    for page_idx in range(4):
        mem_pool.fill_page(page_idx, 0, 0)

    assert page_client.batch_get_into_ptr(keys, ptrs, sizes) == [True] * len(keys)

    for page_idx in range(4):
        assert mem_pool.read_page_k(page_idx)[0] == ord("A") + page_idx
        assert mem_pool.read_page_v(page_idx)[0] == ord("a") + page_idx

    assert page_client.batch_exists_consecutive(keys + ["missing_k"]) == len(keys)
    assert page_client.clear()
    assert page_client.batch_exists_consecutive(keys) == 0


def test_repeated_put_keeps_original_value():
    client = _make_client()
    mem_pool = MockPageFirstKVCache(num_pages=1, page_size=1, element_size=256)

    keys = _expanded_keys(["dedup_key"])
    ptrs, sizes = mem_pool.get_page_buffer_meta([0])

    mem_pool.fill_page(0, ord("A"), ord("B"))
    assert client.batch_put_from_ptr(keys, ptrs, sizes) == [True, True]

    mem_pool.fill_page(0, ord("X"), ord("Y"))
    assert client.batch_put_from_ptr(keys, ptrs, sizes) == [True, True]

    mem_pool.fill_page(0, 0, 0)
    assert client.batch_get_into_ptr(keys, ptrs, sizes) == [True, True]
    assert mem_pool.read_page_k(0)[0] == ord("A")
    assert mem_pool.read_page_v(0)[0] == ord("B")

    assert client.clear()


def test_no_master_clear_allows_new_ranged_put_and_restore(page_client):
    """A successful local clear must reopen every backend for fresh writes."""
    key = "reset-range"
    for cycle in range(3):
        data = (ctypes.c_ubyte * 256)(*([cycle + 1] * 256))
        out = (ctypes.c_ubyte * 256)()
        assert page_client.batch_put_ranges_from_ptr(
            [key], [256], [[ctypes.addressof(data)]], [[256]], [[0]]
        ) == [True]
        assert page_client.batch_get_ranges_into_ptr(
            [key], [[ctypes.addressof(out)]], [[256]], [[0]]
        ) == [True]
        assert bytes(out) == bytes(data)
        assert page_client.clear()
        assert not page_client.exists(key)
