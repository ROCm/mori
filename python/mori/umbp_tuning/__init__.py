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
"""Tuning a UMBP store's pool rules: what can be changed, what to watch, what the counters suggest.

Pure Python and no native module: it imports where a controller runs, which need not be where the
store runs. It talks to no store: a controller reads and writes through its own client, or from
a shell through `mori umbp state | apply` (mori/umbp_entry.py).

    from mori.umbp_tuning import catalog, state

    st = json.loads(client.get_pool_rules_state())
    cat = catalog.catalog(state.facts(st))
    cat.knobs        # one per rule field of every class, with ranges and when it acts
    cat.metrics      # what to read, and from which source
    cat.hints(values, seconds, in_force)   # rule changes the counters put forward

    optimize.tune(samples)                 # standalone decision and ranked policies for replay
    settings.Store(client).get()           # the same as one settings document (`mori umbp settings`)

See src/umbp/doc/pool-rules-tuning.md.
"""

from . import (
    autotune,
    catalog,
    optimize,
    proposals,
    rules,
    settings,
    state,
    writes,
)  # noqa: F401

__all__ = [
    "autotune",
    "catalog",
    "optimize",
    "proposals",
    "rules",
    "settings",
    "state",
    "writes",
]
