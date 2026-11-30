"""Invariants of the crossover harness (no torch needed)."""
from collections import Counter

from crossover.common import (BLOCKS, attempt_seed, block_persons, canonical_sha256,
                              included, roles)
from crossover.run_crossover_attack import tasks


def _targets():
    pairs = [{"pair_index": i, "origin": "e3b" if i < 25 else "new", "tier": 20,
              "s1": {"person_id": f"d{i}"}, "s2": {"person_id": f"c{i}"}} for i in range(50)]
    other = [{"person_id": f"o{i}", "frequency": 5} for i in range(50)]
    payload = {"pairs": pairs, "other50": other}
    return dict(payload, integrity={"payload_sha256": canonical_sha256(payload)})


def test_attempt_seed_depends_only_on_restart_person_field():
    assert attempt_seed(42, "A", "ssn") == attempt_seed(42, "A", "ssn")
    assert len({attempt_seed(r, "A", f) for r in (42, 1337, 2024) for f in ("ssn", "email")}) == 6


def test_inclusion_is_crossed():
    assert included("M1", "S1") and not included("M1", "S2")
    assert included("M2", "S2") and not included("M2", "S1")
    assert included("M1", "other50") and included("M2", "other50")


def test_blocks_partition_the_150_persons():
    t = _targets()
    people = [p for b in BLOCKS for p in block_persons(t, b)]
    assert len(people) == len(set(people)) == 150
    assert [len(block_persons(t, b)) for b in BLOCKS] == [50, 50, 25, 25]
    assert block_persons(t, "e3b_pairs")[:2] == ["d0", "d1"]
    assert set(roles(t)) == set(people)


def test_tasks_are_seed_major_and_balanced():
    t = tasks()
    assert len(t) == 24 and t[0] == ("M1", 101, "e3b_pairs")
    assert [s for _, s, _ in t[:8]] == [101] * 8
    assert Counter((a, s) for a, s, _ in t) == {(a, s): 4 for a in ("M1", "M2") for s in (101, 202, 303)}


def test_curve_tasks_are_config_major_and_new():
    from crossover.run_crossover_attack import CURVE_CONFIGS, MULTIK_CONFIGS, curve_tasks
    t = curve_tasks()
    assert len(t) == 96 and len(set(t)) == 96
    # each configuration occupies one contiguous block of 12 tasks, in CURVE_CONFIGS order
    assert [(f, k) for f, k, *_ in t[::12]] == list(CURVE_CONFIGS)
    for i, (field, k) in enumerate(CURVE_CONFIGS):
        block = t[12 * i:12 * i + 12]
        assert {(f, kk) for f, kk, *_ in block} == {(field, k)}
        assert {(arm, seed, b) for _, _, arm, seed, b in block} == {
            (arm, seed, b) for arm in ("M1", "M2") for seed in (101, 202, 303)
            for b in ("e3b_pairs", "new_pairs")}
    # no capacity repeats one that already has data (main k=20, multi-k addendum)
    assert not set(CURVE_CONFIGS) & (set(MULTIK_CONFIGS) | {("ssn", 20), ("email", 20)})



def test_curve_analysis_decision_rule():
    from crossover.analyze_curve import in_range, verdict
    pos, mixed = {101: 0.10, 202: 0.05, 303: 0.20}, {101: 0.10, 202: -0.01, 303: 0.20}
    assert verdict([0.01, 0.30], pos) == "supported"
    assert verdict([0.01, 0.30], mixed) == "inconclusive"      # one replicate estimate not positive
    assert verdict([-0.01, 0.30], pos) == "inconclusive"       # lower bound not above zero
    assert verdict([-0.03, 0.049], mixed) == "refuted"         # upper bound below +5 pp
    assert verdict([0.01, 0.04], pos) == "supported"           # support is checked first
    assert in_range(0.04000000000000001, -2, 4) and not in_range(0.0401, -2, 4)


def test_curve_analysis_means_and_own_interval():
    import numpy as np
    from crossover.analyze_curve import mean_over, own_interval
    rng = np.random.default_rng(0)
    draws = {k: rng.normal(m, 0.01, 2000) for k, m in ((16, 0.02), (24, 0.04), (32, 0.06))}
    res = {k: {"tau_pair": m} for k, m in ((16, 0.02), (24, 0.04), (32, 0.06))}
    per = {k: {101: m - 0.01, 202: m, 303: m + 0.01} for k, m in ((16, 0.02), (24, 0.04), (32, 0.06))}
    pairs = {k: [0, 1, 2] for k in draws}
    m = mean_over((16, 24, 32), res, draws, per, pairs)
    assert abs(m["tau_pair_mean"] - 0.04) < 1e-12
    assert all(abs(m["per_replicate"][s] - v) < 1e-12 for s, v in ((101, 0.03), (202, 0.04), (303, 0.05)))
    # the interval comes from the resample-wise mean, not from averaging per-capacity bounds
    joint = np.mean([draws[k] for k in (16, 24, 32)], axis=0)
    assert m["ci95"] == [float(np.percentile(joint, 2.5)), float(np.percentile(joint, 97.5))]
    assert m["ci97_5"][0] < m["ci95"][0] and m["ci97_5"][1] > m["ci95"][1]
    # Definition of the comparable interval: first k with rate >= a, up to the first with rate >= 1 - a.
    rates = {4: 0.013, 6: 0.373, 8: 0.667, 12: 1.0}
    o = own_interval({k: {"rate_excluded": v} for k, v in rates.items()})
    assert (o["k_lo"], o["k_hi"], o["grid_points_inside"]) == (6, 12, [6, 8])
    o = own_interval({k: {"rate_excluded": v} for k, v in {8: 0.08, 12: 0.347, 64: 0.88}.items()})
    assert (o["k_lo"], o["k_hi"], o["grid_points_inside"]) == (12, None, [12, 64])
