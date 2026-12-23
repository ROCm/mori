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
"""mori.umbp_tuning.settings: a store's rules and watermarks as one settings document. Pure
Python: the store is a stand-in that keeps tables and pairs as the real one tells them.
"""

import copy
import json
import threading
import urllib.error
import urllib.request

import pytest

from mori.umbp_tuning import rules, settings, state, writes


class FakeStore:
    """What a client of a store does for the document: the state as JSON, a pool's table
    replaced whole (its version counted), a medium's pair replaced on each of its backends.
    """

    def __init__(self, tiers=("DRAM", "SSD")):
        cls = {"admitted": 1, "live": {t: {"keys": 1, "bytes": 100} for t in tiers}}
        start = {
            "kv": {
                "policy": "default",
                "version": 0,
                "default": dict(rules.RULE),
                "rules": {},
            },
            "state": {
                "policy": "start",
                "version": 1,
                "default": dict(rules.RULE),
                "rules": {"32": {**rules.RULE, "weight": 4}},
            },
        }
        self.st = {
            "now_unix_s": 100.0,
            "started_unix_s": 7,
            "eviction_watermarks": {
                t.lower(): {
                    "tier": t,
                    "high": 0.95,
                    "low": 0.9,
                    "version": 0,
                    "at_start": {"high": 0.95, "low": 0.9},
                }
                for t in tiers
            },
            "pools": {
                p: {
                    "table": copy.deepcopy(t),
                    "table_at_start": copy.deepcopy(t),
                    "classes": {
                        tag: copy.deepcopy(cls)
                        for tag in (("10", "20") if p == "kv" else ("1", "32"))
                    },
                }
                for p, t in start.items()
            },
        }
        self.refuse = ""  # a pool whose table the store refuses

    def get_pool_rules_state(self):
        return json.dumps(self.st)

    def set_pool_rules(self, pool, text):
        if pool == self.refuse:
            raise ValueError(f"pool {pool}: refused")
        entry = self.st["pools"][pool]
        entry["table"] = {**json.loads(text), "version": entry["table"]["version"] + 1}

    def set_eviction_watermarks(self, tier, high, low):
        if not 0 < low < high <= 1:
            raise ValueError("watermarks must satisfy 0 < low < high <= 1")
        for w in self.st["eviction_watermarks"].values():
            if w["tier"] == tier:
                w.update(high=high, low=low, version=w["version"] + 1)


def test_every_rule_field_and_watermark_is_a_setting_with_its_start():
    fake = FakeStore()
    doc = settings.Store(fake).get()
    s = doc["settings"]
    assert doc["api"] == "settings/1" and doc["boot_id"] == "7" and doc["revision"] == 1
    assert s["state.32.weight"] == {
        "type": "number",
        "minimum": rules.W_MIN,
        "maximum": rules.W_MAX,
        "scale": "log",
        "current_value": 4,
        "initial_value": 4,
        "description": s["state.32.weight"]["description"],
    }
    assert "scale" not in s["watermarks.DRAM.high"]
    assert s["state.1.retain_s"]["enum"] == list(rules.RETAIN)
    assert s["state.1.promote"]["enum"] == list(rules.PROMOTE)
    assert s["state.1.admit"]["type"] == "boolean"
    # a chain pool's admit and demote are there to be read, and fixed
    assert s["kv.10.admit"] == {
        "type": "boolean",
        "current_value": True,
        "initial_value": True,
        "writable": False,
        "description": s["kv.10.admit"]["description"],
    }
    assert "kv.10.weight" in s and s["kv.10.weight"].get("writable") is not False
    # the top tier's pair, not the last tier's: lowering that one loses data for good
    assert "watermarks.DRAM.high" in s and "watermarks.SSD.high" not in s
    assert all(
        "initial_value" in e for e in s.values() if e.get("writable") is not False
    )


def test_fixed_chain_fields_show_operator_rules():
    fake = FakeStore()
    fake.set_pool_rules(
        "kv",
        json.dumps({"default": {"admit": False}, "rules": {"10": {"demote": False}}}),
    )
    s = settings.Store(fake).get()["settings"]
    for name in ("kv.10.admit", "kv.10.demote"):
        assert s[name]["current_value"] is False and s[name]["initial_value"] is True
        assert s[name]["writable"] is False
    assert s["kv.20.demote"]["current_value"] is True


def test_a_change_by_another_path_is_in_force_and_the_start_stands():
    fake = FakeStore()
    store = settings.Store(fake)
    before = store.get()
    fake.set_pool_rules(
        "state", json.dumps({"policy": "x", "rules": {"32": {"weight": 64}}})
    )
    fake.set_eviction_watermarks("DRAM", 0.99, 0.97)
    doc = store.get()
    w = doc["settings"]["state.32.weight"]
    assert (w["current_value"], w["initial_value"]) == (64, 4)
    assert (
        w["maximum"] == 64
    )  # what is in force is told, outside what a tuner searches too
    assert doc["revision"] > before["revision"] and doc["boot_id"] == before["boot_id"]
    high = doc["settings"]["watermarks.DRAM.high"]
    assert (high["current_value"], high["initial_value"]) == (0.99, 0.95)
    # its range holds the start too, and a write of the start is taken although it is two steps down
    assert high["minimum"] <= 0.95
    code, _ = store.post({"values": {"watermarks.DRAM.low": 0.9}})
    assert code == 200
    assert store.post({"values": {"watermarks.DRAM.high": 0.95}})[0] == 200


def test_a_ladder_tells_a_value_in_force_that_is_none_of_its_steps():
    fake = FakeStore()
    fake.set_pool_rules("state", json.dumps({"rules": {"1": {"retain_s": 300}}}))
    enum = settings.Store(fake).get()["settings"]["state.1.retain_s"]["enum"]
    assert (
        enum[enum.index(256) + 1] == 300
        and enum[-1] == 0
        and len(set(enum)) == len(enum)
    )


def test_a_write_is_taken_whole_or_not_at_all():
    fake = FakeStore()
    store = settings.Store(fake)
    first = json.loads(fake.get_pool_rules_state())
    for values, word in (
        ({"state.1.weight": 2, "state.9.weight": 2}, "not a setting"),
        ({"state.1.weight": 2, "state.32.weight": 64}, "not in"),
        ({"state.1.weight": 2, "state.1.admit": 1}, "not a boolean"),
        ({"state.1.weight": 2, "state.1.retain_s": 33}, "not one of"),
        ({"state.1.weight": 2, "kv.10.admit": False}, "fixed"),
        ({"watermarks.DRAM.low": 0.5}, "not in"),
    ):
        code, reply = store.post({"values": values})
        assert (
            code == 400 and reply["error"] == "invalid" and word in reply["detail"]
        ), reply
        assert json.loads(fake.get_pool_rules_state()) == first
    code, doc = store.post(
        {
            "values": {
                "state.1.weight": 2,
                "kv.20.weight": 0.5,
                "watermarks.DRAM.high": 0.97,
            }
        }
    )
    assert code == 200 and doc["revision"] == 4  # two tables and one pair
    got = {n: e["current_value"] for n, e in doc["settings"].items()}
    assert (got["state.1.weight"], got["kv.20.weight"]) == (2, 0.5)
    assert got["watermarks.DRAM.high"] == 0.97
    assert got["state.32.weight"] == 4  # the rules that were not written stay
    # the store refuses the second pool's table: the first pool's is put back
    fake.refuse = "state"
    before = {n: e["current_value"] for n, e in store.get()["settings"].items()}
    code, reply = store.post({"values": {"kv.10.weight": 8, "state.1.weight": 4}})
    assert code == 400 and "refused" in reply["detail"]
    assert {n: e["current_value"] for n, e in store.get()["settings"].items()} == before


def test_rollback_failure_is_unconfirmed_and_other_tables_are_restored():
    class Client(FakeStore):
        def set_eviction_watermarks(self, *args):
            self.refuse = "state"  # also refuse the first rollback
            raise ValueError("pair refused")

    store = settings.Store(Client())
    values = {"kv.10.weight": 8, "state.1.weight": 4, "watermarks.DRAM.high": 0.97}
    status, reply = store.post({"values": values})
    assert status == 500 and "unconfirmed" in reply["detail"]
    s = store.get()["settings"]
    assert s["state.1.weight"]["current_value"] == 4
    assert s["kv.10.weight"]["current_value"] == 1


@pytest.mark.parametrize("lost_reply", [True, False])
def test_write_confirmation_checks_the_store(lost_reply):
    class Client(FakeStore):
        def set_pool_rules(self, pool, text):
            if lost_reply:
                super().set_pool_rules(pool, text)
                raise ValueError("lost response")
            # Acknowledged, but the readback still has the old value.

    store = settings.Store(Client())
    status, reply = store.post({"values": {"state.1.weight": 2}, "operation_id": "op"})
    assert status == 500 and "unconfirmed" in reply["detail"]
    assert store.get()["operations"] == {}


def test_a_pair_keeps_its_order_and_drops_by_a_step():
    fake = FakeStore()
    store = settings.Store(fake)
    s = store.get()["settings"]
    high, low = s["watermarks.DRAM.high"], s["watermarks.DRAM.low"]
    assert (high["minimum"], high["maximum"]) == (0.93, rules.MARK_MAX)
    assert (low["minimum"], low["maximum"]) == (0.88, 0.94)
    # each value is one its setting takes, and together they cross: refused, nothing written
    code, reply = store.post(
        {"values": {"watermarks.DRAM.high": 0.93, "watermarks.DRAM.low": 0.94}}
    )
    assert code == 400 and "not under" in reply["detail"]
    assert store.get()["revision"] == 1
    # the library's own check lets a drop back to the start through, and no other of that size
    st = json.loads(fake.get_pool_rules_state())
    assert writes.marks_plan(st, {"umbp.watermarks.DRAM.low": 0.8}, state.at_start(st))[
        0
    ]


def test_the_settings_of_a_protected_class_carry_a_caution_and_are_written_all_the_same():
    store = settings.Store(FakeStore(), protect=("umbp.state.1",))
    s = store.get()["settings"]
    told = sorted(n for n, e in s.items() if "caution" in e)
    assert told == [f"state.1.{f}" for f in sorted(rules.FIELD)]
    assert all(isinstance(s[n]["caution"], str) and s[n]["caution"] for n in told)
    assert store.post({"values": {"state.1.weight": 2}})[0] == 200
    plain = settings.Store(FakeStore()).get()["settings"]
    assert not any("caution" in e for e in plain.values())
    # a class by the document's name is the same class, to the caution and the advice
    short = settings.Store(FakeStore(), protect=("state.1",))
    assert short.protect == ("umbp.state.1",)
    s = short.get()["settings"]
    assert sorted(n for n, e in s.items() if "caution" in e) == told
    # a chain class's fixed admit and demote carry it as its other settings do
    chain = settings.Store(FakeStore(), protect=("kv.10",)).get()["settings"]
    assert all("caution" in e for n, e in chain.items() if n.startswith("kv.10."))
    assert chain["kv.10.admit"]["writable"] is False


def test_a_write_can_be_held_to_what_the_writer_read():
    fake = FakeStore()
    store = settings.Store(fake)
    doc = store.get()
    held = {"if_revision": doc["revision"], "if_boot_id": doc["boot_id"]}
    fake.set_eviction_watermarks("DRAM", 0.96, 0.9)  # somebody else writes
    code, reply = store.post({"values": {"state.1.weight": 2}, **held})
    assert (code, reply["error"]) == (409, "conflict")
    held["if_revision"] = store.get()["revision"]
    assert store.post({"values": {"state.1.weight": 2}, **held})[0] == 200
    fake.st["started_unix_s"] = 8  # the store restarted
    held["if_revision"] = store.get()["revision"]
    code, reply = store.post({"values": {"state.1.weight": 4}, **held})
    assert (code, reply["error"]) == (409, "conflict")
    assert store.post({"values": {"state.1.weight": 4}, "if_revision": 1.5})[0] == 400


def test_the_same_operation_is_carried_out_once():
    fake = FakeStore()
    store = settings.Store(fake)
    body = {"values": {"state.1.weight": 2}, "operation_id": "ctl.1@1"}
    code, doc = store.post(body)
    assert code == 200 and doc["operation_id"] == "ctl.1@1"
    assert doc["operations"]["ctl.1@1"] == {
        "state": "succeeded",
        "values": body["values"],
    }
    code, again = store.post(body)
    assert code == 200 and again["revision"] == doc["revision"]
    code, reply = store.post({**body, "values": {"state.1.weight": 4}})
    assert (code, reply["error"]) == (409, "conflict")
    assert store.post({"values": {"state.1.weight": 2}, "operation_id": ""})[0] == 400
    for i in range(settings.OPERATIONS + 2):  # the last ones are kept, no more
        store.post({"values": {"state.1.weight": 2 + i % 2}, "operation_id": f"op{i}"})
    kept = store.get()["operations"]
    assert len(kept) == settings.OPERATIONS and "ctl.1@1" not in kept


def test_an_operation_id_is_scoped_to_one_boot():
    fake = FakeStore()
    store = settings.Store(fake)
    body = {
        "operation_id": "retry",
        "if_boot_id": "7",
        "if_revision": 1,
        "values": {"state.1.weight": 2},
    }
    assert store.post(body)[0] == 200
    assert store.post(body)[0] == 200  # same boot, original revision
    fake.st = FakeStore().st
    fake.st["started_unix_s"] = 8
    assert store.post(body)[0] == 409  # stale even before the next GET
    assert store.get()["operations"] == {}
    code, doc = store.post({**body, "if_boot_id": "8"})
    assert code == 200 and doc["settings"]["state.1.weight"]["current_value"] == 2
    assert store.post(body)[0] == 409  # same ID is now in use on boot 8


def test_a_store_of_one_tier_says_what_has_no_effect():
    s = settings.Store(FakeStore(tiers=("DRAM",))).get()["settings"]
    assert s["state.1.demote"]["applicable"] is False and s["state.1.demote"]["reason"]
    assert "applicable" not in s["state.1.weight"]
    assert not any(n.startswith("watermarks.") for n in s)


def test_a_store_that_does_not_tell_its_start_tells_no_initial_value():
    fake = FakeStore()
    for e in fake.st["pools"].values():
        del e["table_at_start"]
    s = settings.Store(fake).get()["settings"]
    assert "initial_value" not in s["state.1.weight"]
    assert s["state.1.weight"]["current_value"] == 1


def test_advice_keeps_whole_policies_in_optimizer_order(monkeypatch):
    fake = FakeStore()
    store = settings.Store(fake, protect=("umbp.kv.10",), component="cache")
    assert store.get()["advice"] == []
    first = {"umbp.state.32.admit": False, "umbp.state.1.weight": 2}
    second = {"umbp.state.1.demote": False}
    policies = [
        first,
        {**first, "umbp.state.7.weight": 2},  # unknown
        {**first, "umbp.kv.10.weight": 2},  # protected
        {**first, "umbp.kv.20.admit": False},  # fixed
        {**first, "umbp.state.32.weight": -1},  # out of range
        {**first, "oops.state.32.weight": 2},  # wrong namespace
        {"umbp.state.1.weight": 1},  # no change
        second,
    ]
    calls = []

    def tune(samples, **options):
        calls.append(options)
        return {
            "values": {},  # Keeping the current policy won. Alternatives still matter.
            "items": [
                {
                    "values": v,
                    "text": [f"policy {i}"],
                    "classes": [n.rsplit(".", 1)[0] for n in v],
                    "score": 10 - i,
                    "projected_bytes": None,
                }
                for i, v in enumerate(policies)
            ],
        }

    monkeypatch.setattr(settings.optimize, "tune", tune)
    store.sample()
    store.sample()
    advice = store.get()["advice"]
    assert [item["values"] for item in advice] == [
        {"state.32.admit": False, "state.1.weight": 2},
        {"state.1.demote": False},
    ]
    assert advice[0]["why"]["classes"] == ["state.32", "state.1"]
    assert advice[0]["why"]["text"] == "policy 0"
    assert store.get()["advice"] == advice
    assert len(calls) == 1 and calls[0]["top_k"] == 5
    assert calls[0]["protect"] == ("umbp.kv.10",)
    store.sample()
    store.get()
    assert len(calls) == 2
    assert store.post({"values": advice[0]["values"]})[0] == 200
    assert store.get()["advice"] == []  # the profile predates this write
    store.sample()
    assert len(store.samples) == 1
    store.sample()
    monkeypatch.setattr(settings.optimize, "tune", lambda *a, **k: 1 / 0)
    assert store.get()["advice"] == [] and store.get()["settings"]
    fake.st["started_unix_s"] = 8
    store.sample()
    assert len(store.samples) == 1


def test_advice_with_a_write_budget_requires_known_spend(monkeypatch):
    from test_umbp_optimize import BUDGET, LEFT, PROTECTED, SPENT, TB, profile

    samples = profile()
    monkeypatch.setattr(settings.time, "time", lambda: samples[-1]["t"])
    fake = FakeStore()
    fake.st = samples[-1]["state"]
    facts = {BUDGET: 5.5, LEFT: 85400}
    store = settings.Store(fake, protect=PROTECTED, top_k=2, facts=lambda window: facts)
    store.samples.extend(samples)
    assert store.get()["advice"] == []
    facts[SPENT] = 0
    advice = store.get()["advice"]
    assert len(advice) == 2
    assert advice[0]["why"]["score_mb_per_s"] >= advice[1]["why"]["score_mb_per_s"]
    for item in advice:
        # Both classes must change for the projected daily writes to fit.
        assert {n.rsplit(".", 1)[0] for n in item["values"]} == {"state.20", "state.30"}
        assert item["why"]["projected_bytes"] <= facts[BUDGET] * TB
    facts[SPENT] = 6 * TB
    assert store.get()["advice"] == []


@pytest.mark.parametrize("prefix", ["", "umbp."])
def test_a_pool_named_umbp_is_protected_by_either_name(monkeypatch, prefix):
    from test_umbp_optimize import profile

    samples = profile()
    for sample in samples:
        pools = sample["state"]["pools"]
        pools["umbp"] = pools.pop("state")
    monkeypatch.setattr(settings.time, "time", lambda: samples[-1]["t"])
    fake = FakeStore()
    fake.st = samples[-1]["state"]
    store = settings.Store(fake, protect=(prefix + "umbp.1", prefix + "umbp.20"))
    store.samples.extend(samples)
    assert store.protect == ("umbp.umbp.1", "umbp.umbp.20")
    doc = store.get()
    told = sorted(n for n, e in doc["settings"].items() if "caution" in e)
    assert told == sorted(f"umbp.{t}.{f}" for t in ("1", "20") for f in rules.FIELD)
    # Left free, class 1 is changed first and class 20 next.
    assert doc["advice"]
    for item in doc["advice"]:
        assert {n.rsplit(".", 1)[0] for n in item["values"]} == {"umbp.30"}


@pytest.mark.parametrize("change", ["policy", "boot", "counter"])
def test_class_lifetime_and_rate_window(monkeypatch, change):
    from test_umbp_optimize import B, profile

    fake = FakeStore()
    store = settings.Store(fake, window_s=200, every_s=100)
    monkeypatch.setattr(settings.time, "time", lambda: fake.st["now_unix_s"])
    for sample in profile(times=(0, 100, 200, 300, 400, 500)):
        fake.st = sample["state"]
        if sample["t"] >= 400:
            pool = fake.st["pools"]["state"]
            if change == "boot":
                fake.st["started_unix_s"] += 1
            else:
                pool["table"].update(version=1, rules={"20": {"weight": 2}})
                if change == "counter":
                    pool["classes"]["30"]["declared"] -= 1000
        store.sample()
        if sample["t"] == 300:
            window = list(store.samples)
            row = settings.optimize.snapshot(window)["classes"][B]
            assert window[-1]["t"] - window[0]["t"] == 200 < row["stay"]
            assert row["age"] == 300 and row["fixed"] is None
    window = list(store.samples)
    assert len(window) == 2 and window[-1]["t"] - window[0]["t"] == 100
    row = settings.optimize.snapshot(window)["classes"][B]
    if change == "policy":
        assert row["age"] == 500 and row["fixed"] is None
    else:
        assert row["age"] == 100 and row["fixed"] == settings.optimize.YOUNG


def test_retagged_keys_can_still_spill_when_admission_is_off(monkeypatch):
    from test_umbp_optimize import BUDGET, PROTECTED, SPENT, TB, profile

    samples = profile(a=0)
    monkeypatch.setattr(settings.time, "time", lambda: samples[-1]["t"])
    for s in samples:
        pool = s["state"]["pools"]["state"]
        pool["table"]["rules"] = {"20": {"admit": False}}
        row = pool["classes"]["20"]
        row["admitted"] = row["admitted_bytes"] = 0
    fake = FakeStore()
    fake.st = samples[-1]["state"]
    store = settings.Store(fake, protect=PROTECTED, facts={BUDGET: 6.5, SPENT: 0})
    store.samples.extend(samples)
    items = store.get()["advice"]
    assert items[0]["values"] == {"state.20.demote": False}
    assert {"state.20.demote": False, "state.20.weight": 16} in [
        i["values"] for i in items
    ]
    assert all(i["why"]["projected_bytes"] <= 6.5 * TB for i in items)


def test_settings_window_must_fit_two_samples():
    with pytest.raises(ValueError, match="every_s"):
        settings.Store(None, window_s=30, every_s=30)


def test_cached_advice_expires_when_sampling_stops(monkeypatch):
    from test_umbp_optimize import profile

    samples = profile(full=True)
    fake = FakeStore()
    fake.st = samples[-1]["state"]
    store = settings.Store(fake, window_s=1200)
    store.samples.extend(samples)
    monkeypatch.setattr(settings.time, "time", lambda: samples[-1]["t"])
    assert store.get()["advice"]
    monkeypatch.setattr(settings.time, "time", lambda: samples[-1]["t"] + 1201)
    assert store.get()["advice"] == []


def test_auth_modes_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        settings.serve(settings.Store(FakeStore()), admin_key="key", open_writes=True)


def _call(url, body=None, key="", kind="application/json"):
    data = (
        None
        if body is None
        else (body if isinstance(body, bytes) else json.dumps(body).encode())
    )
    headers = {"Content-Type": kind} if data is not None else {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, data, headers), timeout=10
        ) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


@pytest.fixture
def served():
    made = []

    def start(**kw):
        server = settings.serve(settings.Store(FakeStore()), port=0, **kw)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        made.append(server)
        return "http://%s:%d/settings" % server.server_address[:2]

    yield start
    for server in made:
        server.shutdown()
        server.server_close()


def test_over_http_a_write_needs_the_credential_and_json(served):
    url = served(admin_key="s3cret")
    code, doc = _call(url)
    assert code == 200 and doc["api"] == "settings/1"  # reads are open
    write = {"values": {"state.1.weight": 2}}
    assert _call(url, write)[0] == 401
    assert _call(url, write, key="wrong")[0] == 401
    assert _call(url)[1]["revision"] == doc["revision"]
    assert _call(url, write, key="s3cret", kind="text/plain")[0] == 415
    assert _call(url, b"{not json", key="s3cret")[0] == 400
    code, after = _call(url, write, key="s3cret")
    assert code == 200 and after["settings"]["state.1.weight"]["current_value"] == 2
    assert _call(url.replace("/settings", "/other"))[0] == 404
    # no credential is set up: no write is taken, whatever it carries
    assert _call(served(), write, key="s3cret")[0] == 403
    # behind a gateway that checks: none is asked for here
    assert _call(served(open_writes=True), write)[0] == 200
