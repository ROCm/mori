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
"""The Triton GEMMs of the fused ops (``--gemm-impl triton``): their launch
configurations without aiter, and the stream they launch on.

CI's image has no aiter, so every launch configuration there is a pinned copy of
aiter 99211b6f4's: ``bf16_config``'s, and ``fp8_config``'s for the four fp8
quantisations (``ag_gemm_config`` is its ptpc). These cases hide aiter and check
what the fallback gives, on the CPU. The launchers take the FlyDSL launchers'
``stream`` but Triton launches on torch's current stream, so they refuse any
other.
"""

import sys

import pytest

#: Each fp8 quantisation's pinned tile, (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K).
PINNED_TILES = {
    "ptpc": (128, 128, 128),
    "blockscale": (128, 256, 128),
    "mxfp8": (128, 128, 256),
    "mxfp8_raw": (128, 128, 256),
}


def _hide_aiter(monkeypatch):
    """Make every import of aiter fail, as in an image without it."""
    for name in [n for n in sys.modules if n.split(".")[0] == "aiter"] + ["aiter"]:
        monkeypatch.setitem(sys.modules, name, None)


@pytest.mark.parametrize("quant", list(PINNED_TILES))
def test_fp8_config_falls_back_to_the_pinned_tile_without_aiter(quant, monkeypatch):
    pytest.importorskip("triton")
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    _hide_aiter(monkeypatch)
    with pytest.warns(UserWarning, match="using the pinned copy"):
        config = fp8_config(quant, 4096, 5120, 2048)
    assert config["config_source"] == "pinned-99211b6f4", config
    tile = tuple(config[f"BLOCK_SIZE_{d}"] for d in "MNK")
    assert tile == PINNED_TILES[quant], config
    # What every fused caller requires of a config.
    assert config["NUM_KSPLIT"] == 1 and not config.get("FUSED_SPLITK"), config
    assert config["SPLITK_BLOCK_SIZE"] == 2048, config


@pytest.mark.parametrize("quant", list(PINNED_TILES))
def test_fp8_config_still_needs_aiter_at_or_below_m_512(quant, monkeypatch):
    """The small-M buckets are not pinned: there the missing aiter is the error."""
    pytest.importorskip("triton")
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    _hide_aiter(monkeypatch)
    with pytest.raises(ImportError):
        fp8_config(quant, 512, 5120, 2048)


def test_ag_gemm_config_is_fp8_configs_ptpc(monkeypatch):
    pytest.importorskip("triton")
    from mori.ops.ag_gemm.kernels_triton import ag_gemm_config
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    _hide_aiter(monkeypatch)
    with pytest.warns(UserWarning):
        assert ag_gemm_config(4096, 6400, 7168) == fp8_config("ptpc", 4096, 6400, 7168)


def test_the_launchers_refuse_a_stream_that_is_not_the_current_one():
    torch = pytest.importorskip("torch")
    fx = pytest.importorskip("flydsl.expr")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from mori.ops.gemm_ar.kernels_triton_bf16 import _check_stream

    side = torch.cuda.Stream()
    for given in (None, fx.Stream(torch.cuda.current_stream())):
        _check_stream(given)
    with pytest.raises(ValueError, match="current stream"):
        _check_stream(fx.Stream(side))
    with torch.cuda.stream(side):
        for given in (fx.Stream(side), side, side.cuda_stream):
            _check_stream(given)
        with pytest.raises(ValueError, match="current stream"):
            _check_stream(fx.Stream(None))  # the null stream
