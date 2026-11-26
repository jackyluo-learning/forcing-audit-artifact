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
