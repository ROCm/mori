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
import pytest

umbp = pytest.importorskip("mori.umbp")


def test_config_constructor_reads_environment(monkeypatch):
    monkeypatch.setenv("UMBP_SIM_ENABLE", "1")
    monkeypatch.setenv("UMBP_SIM_PROFILE", "/tmp/sim-profile.json")
    monkeypatch.setenv("UMBP_SSD_SINGLE_FLIGHT", "0")
    cfg = umbp.UMBPConfig()
    assert cfg.sim.enabled
    assert cfg.sim.profile_path == "/tmp/sim-profile.json"
    assert not cfg.ssd.single_flight_reads


def test_standalone_tenant_config_round_trip():
    standalone = umbp.UMBPStandaloneProcessConfig()
    assert standalone.tenant_id == ""
    assert standalone.tenant_dram_budgets == {}

    # Exercise the full uint64_t range across Python and C++ without allocating DRAM.
    budgets = {"blue": (1 << 64) - 1, "green": 0}
    standalone.tenant_id = "blue"
    standalone.tenant_dram_budgets = budgets
    cfg = umbp.UMBPConfig()
    cfg.standalone_process = standalone
    assert cfg.standalone_process.tenant_id == "blue"
    assert cfg.standalone_process.tenant_dram_budgets == budgets


@pytest.mark.parametrize("invalid_budget", [-1, 1 << 64, "8192"])
def test_standalone_budget_assignment_rejects_invalid_values(invalid_budget):
    standalone = umbp.UMBPStandaloneProcessConfig()
    standalone.tenant_dram_budgets = {"blue": 8192}
    with pytest.raises(TypeError):
        standalone.tenant_dram_budgets = {"green": invalid_budget}
    assert standalone.tenant_dram_budgets == {"blue": 8192}
