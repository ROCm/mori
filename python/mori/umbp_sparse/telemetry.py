# SPDX-License-Identifier: MIT
# Copyright Advanced Micro Devices, Inc.
"""Post-drain debug data. No tokens, tensors, page addresses or raw KV."""

from collections import OrderedDict, defaultdict


def observations(records, rank, cohort, layer, history):
    """Stable rows within one immutable cohort. Counters include cold step 0."""
    previous = [(0, 0)] * len(records[0])
    for step, batch in enumerate(records):
        if len(batch) != len(previous):
            raise ValueError("row count changed")
        for row, (misses, hits, *ids) in enumerate(batch):
            picks = [i for i in ids if 0 <= i < history]
            blocks = list(dict.fromkeys(picks))
            miss = misses - previous[row][0]
            hit = hits - previous[row][1]
            if min(hit, miss) < 0 or miss + hit != len(blocks):
                raise ValueError("selection and window counters disagree")
            previous[row] = misses, hits
            yield {
                "rank": rank,
                "cohort": cohort,
                "layer": layer,
                "row": row,
                "step": step,
                "blocks": blocks,
                "duplicates": len(picks) - len(blocks),
                "suffix": sum(i >= history for i in ids),
                "hits": hit,
                "misses": miss,
                "refill_bytes": miss * 4096,
            }


def simulate(records, hbm_pages, dram_pages):
    """Counterfactual independent LRU tiers per rank, cold at each cohort.

    Probe the whole layer batch before inserting in row/pick order. DRAM is
    accessed on HBM miss only. Counts are not measurements of SSD traffic.
    The cohort identifier must change on every new publication.
    """
    if min(hbm_pages, dram_pages) < 0:
        raise ValueError("negative capacity")
    groups = defaultdict(list)
    for r in records:
        groups[r["rank"], r["cohort"], r["step"], r["layer"]].append(r)

    def touch(cache, capacity, key):
        if capacity:
            cache[key] = None
            cache.move_to_end(key)
            if len(cache) > capacity:
                cache.popitem(last=False)

    epoch = None
    for (rank, cohort, step, layer), rows in sorted(groups.items()):
        if epoch != (rank, cohort):
            hbm, dram = OrderedDict(), OrderedDict()
            epoch = rank, cohort
        keys = [
            (layer, r["row"], i)
            for r in sorted(rows, key=lambda v: v["row"])
            for i in r["blocks"]
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate block in step")
        cold = [key for key in keys if key not in hbm]
        ssd = sum(key not in dram for key in cold)
        for key in keys:
            touch(hbm, hbm_pages, key)
        for key in cold:
            touch(dram, dram_pages, key)
        yield {
            "rank": rank,
            "cohort": cohort,
            "step": step,
            "layer": layer,
            "hbm": len(keys) - len(cold),
            "dram": len(cold) - ssd,
            "ssd": ssd,
            "ssd_bytes": 4096 * ssd,
        }
