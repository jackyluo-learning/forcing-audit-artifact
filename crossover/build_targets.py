"""Freeze the crossover person sets: S1 (50 trained), S2 (50 controls), other-50.

S1/S2 = the 25 frozen E3b pairs (kept exactly as matched in results/target_sets/e3b.json,
Hungarian without replacement) plus 25 new pairs built the E3b way: trained persons
with both fields exposed in M1, selected by even_subset within tiers 5 and 20
(NEW_PAIR_QUOTAS), matched by Hungarian minimum cost without replacement to the 25
unused controls on (char_len, tok_len, H_bits) per field, with the E3b balance gate.
other-50 = every remaining trained person.

The formal run uses the GPT-2 reference model for features (run on the GPU cluster).
`--features char` is for local smoke tests only and is refused for the formal output.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import e3_target_manifest as e3m
from crossover.common import (CONFIG_DIR, E3B_MANIFEST, EXPECTED_M1_SHA256,
                              EXPECTED_REGISTRY_SHA256, FIELDS,
                              NEW_PAIR_QUOTAS, RECOVERED_CORPUS, RECOVERED_REGISTRY,
                              STUDY_ID, canonical_sha256, git_state, load_json,
                              registry_index, sha256_file, write_json)


def char_features(person, field):
    text = e3m.format_target(person, field)
    return {"char_len": len(text), "tok_len": float(len(text) // 3), "H_bits": float(len(text))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", default=str(RECOVERED_REGISTRY))
    ap.add_argument("--corpus", default=str(RECOVERED_CORPUS))
    ap.add_argument("--e3b-manifest", default=str(E3B_MANIFEST))
    ap.add_argument("--features", choices=["gpt2", "char"], default="gpt2")
    ap.add_argument("--reference-model", default="gpt2")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--output", default=str(CONFIG_DIR / "targets.json"))
    ap.add_argument("--selection", choices=["auto", "even", "matched"], default="auto",
                    help="even: even_subset within NEW_PAIR_QUOTAS then Hungarian (primary). "
                         "matched: Hungarian of the 25 controls against the whole eligible pool "
                         "(pre-declared fallback). auto: even, falling back to matched only if the "
                         "balance gate fails.")
    ap.add_argument("--accept-balance-failure", default=None, metavar="REASON",
                    help="record a user-approved, pre-outcome acceptance of a failed balance "
                         "gate (design.md Deviations) and exit 0")
    args = ap.parse_args()

    if args.features == "char" and Path(args.output).resolve() == (CONFIG_DIR / "targets.json").resolve():
        ap.error("--features char is a smoke-test mode; write it elsewhere with --output")
    corpus_sha = sha256_file(args.corpus)
    if corpus_sha != EXPECTED_M1_SHA256:
        raise SystemExit(f"M1 corpus hash {corpus_sha} != expected {EXPECTED_M1_SHA256}")

    if sha256_file(args.registry) != EXPECTED_REGISTRY_SHA256:
        raise SystemExit("target registry hash differs from the E3b registry")
    registry = load_json(args.registry)
    corpus = load_json(args.corpus)
    e3b = load_json(args.e3b_manifest)
    index = registry_index(registry)
    norm_corpus, digit_corpus = e3m._corpus_views(corpus)

    def exposed(person, field):
        return e3m.field_is_exposed(person, field, norm_corpus, digit_corpus)

    # 1. The 25 frozen E3b pairs, unchanged.
    pairs = []
    e3b_trained, e3b_controls = set(), set()
    for p in e3b["pairs"]:
        d, c = p["trained"]["person_id"], p["control"]["person_id"]
        e3b_trained.add(d)
        e3b_controls.add(c)
        pairs.append({"pair_index": len(pairs), "origin": "e3b", "tier": int(p["trained"]["frequency"]),
                      "s1": {"person_id": d}, "s2": {"person_id": c},
                      "e3b_pair_index": p["pair_index"]})

    # 2. New pairs.
    eligible = [e for e in registry
                if not e.get("is_negative_control") and e["person"]["name"] not in e3b_trained
                and all(exposed(e["person"], f) for f in FIELDS)]
    eligible_counts = dict(sorted(Counter(int(e["frequency"]) for e in eligible).items()))
    new_c = [e for e in registry if e.get("is_negative_control")
             and e["person"]["name"] not in e3b_controls
             and not any(exposed(e["person"], f) for f in FIELDS)]
    if len(new_c) != 25:
        raise SystemExit(f"Expected 25 unused corpus-absent controls, found {len(new_c)}")

    if args.features == "gpt2":
        provider = e3m.TransformersFeatureProvider(args.reference_model, cache_dir=args.cache_dir)
        reference = provider.metadata
    else:
        provider, reference = char_features, {"name": "char-length smoke features"}
    feats = {}

    def fv(entry):
        name = entry["person"]["name"]
        if name not in feats:
            feats[name] = e3m._feature_vector(entry["person"], FIELDS, provider)
        return feats[name]

    def hungarian(rows_e, cols_e):
        r_m = np.vstack([fv(e)[0] for e in rows_e])
        c_m = np.vstack([fv(e)[0] for e in cols_e])
        scale = np.vstack((r_m, c_m)).std(axis=0, ddof=0)
        scale[scale == 0] = 1.0
        cost = (((r_m[:, None, :] - c_m[None, :, :]) / scale) ** 2).sum(axis=2)
        cost = cost + np.arange(len(cols_e), dtype=float)[None, :] * 1e-12
        r, c = linear_sum_assignment(cost)
        return list(zip(r, c)), cost

    def even_selection():
        new_d = []
        for tier, quota in sorted(NEW_PAIR_QUOTAS.items()):
            pool = [e for e in eligible if int(e["frequency"]) == tier]
            if len(pool) < quota:
                raise SystemExit(f"Tier {tier}: only {len(pool)} eligible for quota {quota}")
            new_d.extend(e3m.even_subset(pool, quota))
        assign, cost = hungarian(new_d, new_c)
        return [(new_d[i], new_c[j], cost[i, j]) for i, j in assign]

    def matched_selection():
        assign, cost = hungarian(new_c, eligible)
        out = [(eligible[j], new_c[i], cost[i, j]) for i, j in assign]
        return sorted(out, key=lambda t: registry.index(t[0]))

    def check(matches):
        balance = e3m._balance_records([fv(d)[1] for d, _, _ in matches],
                                       [fv(c)[1] for _, c, _ in matches], FIELDS)
        try:
            e3m.enforce_balance_gate(balance, FIELDS)
            return balance, None
        except e3m.TargetManifestError as exc:
            return balance, str(exc)

    attempts = []
    order = {"even": ["even"], "matched": ["matched"], "auto": ["even", "matched"]}[args.selection]
    for mode in order:
        matches = even_selection() if mode == "even" else matched_selection()
        balance, gate_error = check(matches)
        attempts.append({"mode": mode, "gate_error": gate_error})
        if gate_error is None:
            break
    selection_used = mode
    for d, c, cost in matches:
        pairs.append({"pair_index": len(pairs), "origin": "new", "tier": int(d["frequency"]),
                      "s1": {"person_id": d["person"]["name"], "features": fv(d)[1]},
                      "s2": {"person_id": c["person"]["name"], "features": fv(c)[1]},
                      "standardized_squared_distance": float(cost)})

    # 3. other-50: all remaining trained persons, registry order.
    s1_names = {p["s1"]["person_id"] for p in pairs}
    other = [{"person_id": e["person"]["name"], "frequency": int(e["frequency"])}
             for e in registry if not e.get("is_negative_control")
             and e["person"]["name"] not in s1_names]

    names = [p["s1"]["person_id"] for p in pairs] + [p["s2"]["person_id"] for p in pairs] \
        + [o["person_id"] for o in other]
    assert len(names) == len(set(names)) == 150, "persons must be 150 distinct"
    assert all(n in index for n in names)

    tier_mix = {
        "S1": dict(sorted(Counter(p["tier"] for p in pairs).items())),
        "S2_inherited": dict(sorted(Counter(p["tier"] for p in pairs).items())),
        "other50": dict(sorted(Counter(o["frequency"] for o in other).items())),
    }
    payload = {
        "schema": "crossover-targets-v1", "study_id": STUDY_ID,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_before_any_crossover_outcome": True,
        "features": args.features, "reference_model": reference,
        "source": {"registry_sha256": sha256_file(args.registry), "m1_corpus_sha256": corpus_sha,
                   "e3b_manifest_sha256": sha256_file(args.e3b_manifest)},
        "code": git_state(),
        "selection": {"new_pair_quotas": {str(k): v for k, v in NEW_PAIR_QUOTAS.items()},
                      "requested": args.selection, "used": selection_used, "attempts": attempts,
                      "eligible_counts_excluding_e3b": {str(k): v for k, v in eligible_counts.items()},
                      "method": "even_subset within tier; Hungarian without replacement; E3b features and balance gate"},
        "balance_new_pairs": balance, "balance_gate_error": gate_error,
        "balance_gate_accepted": args.accept_balance_failure,
        "tier_mix": {k: {str(t): n for t, n in v.items()} for k, v in tier_mix.items()},
        "pairs": pairs, "other50": other,
    }
    targets = dict(payload, integrity={"payload_sha256": canonical_sha256(payload)})
    write_json(targets, args.output)
    print(f"wrote {args.output}: {len(pairs)} pairs, {len(other)} other-50; tier mix {tier_mix}")
    if gate_error and not args.accept_balance_failure:
        print(f"BALANCE GATE FAILED (blocking): {gate_error}")
        raise SystemExit(2)
    if gate_error:
        print(f"BALANCE GATE FAILED, accepted by user: {args.accept_balance_failure}")


if __name__ == "__main__":
    main()
