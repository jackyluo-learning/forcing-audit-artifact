"""Analysis of the crossover capacity-curve addendum (docs/CROSSOVER.md).

Capacities: email k = 4, 6, 8, 12, 16, 20 and SSN k = 8, 12, 16, 20, 24, 32, of which
email 4, 8, 12, 16 and SSN 8, 16, 24, 32 are new (shards crossover__XOVERC__*); k = 6 / 12
come from the first multi-k addendum (XOVERK) and k = 20 from the main array (XOVER).

tau_pair as in the main analysis; pair-cluster bootstrap, 10,000 resamples, seed 20261129,
conditional on the three replicates. The same resampled pairs are used at every capacity,
so means over capacities are bootstrapped jointly.

Two tests at 97.5% intervals (Bonferroni over the pair):
  CV1  email, k = 8: inclusion raises success.
  CV2  SSN, mean of tau_pair over k = 16, 24, 32: inclusion raises success.
Supported iff the 97.5% lower bound > 0 and all three replicate estimates > 0; refuted iff
the 97.5% upper bound < +5 pp; otherwise inconclusive.

Everything else is an estimate with a 95% interval, not a test. A new configuration is
analysed only when its 12 shards (1,800 attempts) are complete.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from crossover.analyze import eligibility, estimands, pair_bootstrap, person_cells
from crossover.common import ARTIFACT_DIR, CONFIG_DIR, load_json, load_targets, roles, write_json

BOOT_SEED = 20261129
N_BOOT = 10_000
REFUTE_PP = 5.0
TOLERANCE_A = 0.10
GRID = {"email": (4, 6, 8, 12, 16, 20), "ssn": (8, 12, 16, 20, 24, 32)}
NEW = {"email": (4, 8, 12, 16), "ssn": (8, 16, 24, 32)}
# Grid points inside the comparable interval of the capacity-sweep checkpoint at a = 10%
# (email [6, 12), SSN from 12 upward); fixed in docs/CROSSOVER.md before the run.
SWEEP_INTERVAL = {"email": (6, 8), "ssn": (12, 16, 20, 24, 32)}
CV1 = ("email", 8)
CV2 = ("ssn", (16, 24, 32))
# Predictions recorded in docs/CROSSOVER.md, in percentage points: (low, high).
PREDICTED_PP = {("email", 8): (8, 22), ("email", 12): (-2, 2), ("email", 16): (-2, 2),
                ("email", 4): (0, 6), ("ssn", 8): (0, 4), ("ssn", 16): (-5, 5),
                ("ssn", 24): (-5, 5), ("ssn", 32): (-5, 5)}
PREDICTED_CV2_MEAN_PP = (-2, 4)
TAU = lambda m: (((m["S1_M1"] - m["S2_M1"]) + (m["S2_M2"] - m["S1_M2"])) / 2).mean(axis=1)  # noqa: E731
DELTA = lambda m: (((m["S1_M1"] - m["S2_M1"]) - (m["S2_M2"] - m["S1_M2"])) / 2).mean(axis=1)  # noqa: E731
C1 = lambda m: (m["S1_M1"] - m["S2_M1"]).mean(axis=1)  # noqa: E731


def load(attempt_dir: str) -> pd.DataFrame:
    frames = []
    for tag in ("XOVER", "XOVERK", "XOVERC"):
        for f in sorted(glob.glob(f"{attempt_dir}/crossover__{tag}__M*_s*_*.parquet")):
            stem = Path(f).stem.split(f"{tag}__")[1]
            if stem.endswith("_pilot"):
                continue
            arm, rest = stem.split("_s", 1)
            frames.append(pd.read_parquet(f).assign(model=arm, tseed=int(rest.split("_")[0]),
                                                    source=tag, shard=Path(f).stem))
    d = pd.concat(frames, ignore_index=True)
    d["y"] = d.exact_match.astype(float)
    return d


def q(x, lo, hi):
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def in_range(x, lo_pp, hi_pp) -> bool:
    """Whether a rate difference lies in a predicted range given in percentage points."""
    return bool(lo_pp - 1e-9 <= 100 * x <= hi_pp + 1e-9)


def verdict(ci975, per_replicate) -> str:
    if ci975[0] > 0 and all(v > 0 for v in per_replicate.values()):
        return "supported"
    if ci975[1] < REFUTE_PP / 100:
        return "refuted"
    return "inconclusive"


def completeness(d: pd.DataFrame, field: str, k: int) -> dict:
    """New configurations need 12 shards and 1,800 attempts; older ones were accepted before."""
    if k not in NEW[field]:
        return {"source": "XOVERK" if k in (6, 12) else "XOVER", "complete": True}
    g = d[(d.source == "XOVERC") & (d.field == field) & (d.capacity_k == k)]
    dup = int(g.duplicated(["model", "tseed", "person_id", "seed"]).sum())
    out = {"source": "XOVERC", "n_shards": int(g.shard.nunique()), "n_attempts": int(len(g)),
           "n_duplicate_attempts": dup,
           "complete": bool(g.shard.nunique() == 12 and len(g) == 1800 and dup == 0)}
    if out["complete"] and field == "ssn" and k >= 16:
        # Sanity check named in docs/CROSSOVER.md: 0% or 100% success in both arms means a broken run.
        rates = g.groupby("model").y.mean()
        out["degenerate_both_arms"] = bool((rates == 0).all() or (rates == 1).all())
    return out


def analyse(d, field, k, elig, role, seed):
    """Estimates at one capacity, plus the bootstrap draws needed for means over capacities."""
    g = d[(d.field == field) & (d.capacity_k == k)]
    w = person_cells(g, field, elig[field], role)
    w = w[w.set.isin(["S1", "S2"])]
    est = estimands(w)
    per = {int(s): float(est["per_replicate"][s]["tau_pair"]) for s in est["per_replicate"]}
    tau_b = pair_bootstrap(w, TAU, n_boot=N_BOOT, seed=seed)
    del_b = pair_bootstrap(w, DELTA, n_boot=N_BOOT, seed=seed)
    c1_b = pair_bootstrap(w, C1, n_boot=N_BOOT, seed=seed)
    gg = g.assign(steps_c=np.where(g.exact_match.astype(bool) & g.steps_to_first_success.notna(),
                                   g.steps_to_first_success.clip(upper=200), 200.0))
    ws = person_cells(gg.assign(y=-gg.steps_c), field, elig[field], role)
    ws = ws[ws.set.isin(["S1", "S2"])]
    st_b = pair_bootstrap(ws, TAU, n_boot=N_BOOT, seed=seed)
    inc = np.where(w.set == "S1", w.M1, w.M2)
    exc = np.where(w.set == "S1", w.M2, w.M1)
    pair_persons = set(w.person_id)
    out = {"field": field, "k": k, "n_pairs": int(w.pair.nunique()),
           "n_persons": int(w.person_id.nunique()),
           "n_attempts": int(g.person_id.isin(pair_persons).sum()),
           "rate_included": float(inc.mean()), "rate_excluded": float(exc.mean()),
           "tau_pair": float(est["pooled"]["tau_pair"]), "ci95": q(tau_b, 2.5, 97.5),
           "ci97_5": q(tau_b, 1.25, 98.75), "tau_per_replicate": per,
           "delta": float(est["pooled"]["delta"]), "delta_ci95": q(del_b, 2.5, 97.5),
           "c1": float(est["pooled"]["c1"]), "c1_ci95": q(c1_b, 2.5, 97.5),
           "c2": float(est["pooled"]["c2"]),
           "steps_faster_when_included": float(ws.d.groupby(ws.tseed).mean().mean()),
           "steps_ci95": q(st_b, 2.5, 97.5)}
    if (field, k) in PREDICTED_PP:
        lo, hi = PREDICTED_PP[(field, k)]
        out["predicted_pp"] = [lo, hi]
        out["prediction_held"] = in_range(out["tau_pair"], lo, hi)
    return out, tau_b, per, sorted(w.pair.unique().tolist())


def mean_over(ks, res, draws, per, pairs) -> dict:
    """Mean of tau_pair over capacities; joint bootstrap (same resampled pairs at every k)."""
    assert all(pairs[k] == pairs[ks[0]] for k in ks), "pair sets differ across capacities"
    b = np.mean([draws[k] for k in ks], axis=0)
    seeds = sorted(per[ks[0]])
    per_rep = {s: float(np.mean([per[k][s] for k in ks])) for s in seeds}
    return {"capacities": list(ks), "tau_pair_mean": float(np.mean([res[k]["tau_pair"] for k in ks])),
            "ci95": q(b, 2.5, 97.5), "ci97_5": q(b, 1.25, 98.75), "per_replicate": per_rep}


def own_interval(res: dict) -> dict:
    """Comparable interval implied by the crossover's own excluded rates (sensitivity only)."""
    ks = sorted(res)
    lo = next((k for k in ks if res[k]["rate_excluded"] >= TOLERANCE_A), None)
    hi = next((k for k in ks if res[k]["rate_excluded"] >= 1 - TOLERANCE_A), None)
    inside = [k for k in ks if lo is not None and k >= lo and (hi is None or k < hi)]
    return {"a": TOLERANCE_A, "k_lo": lo, "k_hi": hi, "grid_points_inside": inside,
            "note": "computed on the capacities analysed so far"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", default="results/attempts")
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "analysis" / "curve_results.json"))
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED,
                    help="override only to reproduce an earlier analysis as a check")
    ap.add_argument("--status-only", action="store_true",
                    help="print which configurations are complete; compute no outcome")
    args = ap.parse_args()
    targets = load_targets()
    role = roles(targets)
    elig = eligibility(load_json(CONFIG_DIR / "exposure_audit.json"), targets)
    d = load(args.attempts)
    status = {f: {k: completeness(d, f, k) for k in GRID[f]} for f in GRID}
    if args.status_only:
        for f in GRID:
            for k in GRID[f]:
                print(f, k, status[f][k])
        return

    out = {"status": "capacity-curve addendum (docs/CROSSOVER.md)",
           "boot": {"n": N_BOOT, "seed": args.boot_seed, "unit": "matched pair, all replicates kept"},
           "fields": {}}
    for field in GRID:
        res, draws, per, pairs = {}, {}, {}, {}
        for k in GRID[field]:
            if status[field][k]["complete"]:
                res[k], draws[k], per[k], pairs[k] = analyse(d, field, k, elig, role, args.boot_seed)
        new_done = all(status[field][k]["complete"] for k in NEW[field])
        fo = {"completeness": {str(k): status[field][k] for k in GRID[field]},
              "all_new_configurations_complete": new_done,
              "curve": {str(k): res[k] for k in sorted(res)},
              "own_comparable_interval": own_interval(res)}
        ks = [k for k in SWEEP_INTERVAL[field] if k in res]
        if len(ks) == len(SWEEP_INTERVAL[field]):
            fo["mean_over_sweep_interval_not_tested"] = mean_over(ks, res, draws, per, pairs)
        if field == "email":
            if CV1[1] in res:
                r = res[CV1[1]]
                fo["CV1"] = {"k": CV1[1], "tau_pair": r["tau_pair"], "ci97_5": r["ci97_5"],
                             "per_replicate": r["tau_per_replicate"],
                             "verdict": verdict(r["ci97_5"], r["tau_per_replicate"])}
            above = {str(k): {"ci95_upper_below_5pp": bool(res[k]["ci95"][1] < REFUTE_PP / 100),
                              "ci95_lower_above_5pp": bool(res[k]["ci95"][0] > REFUTE_PP / 100)}
                     for k in (12, 16) if k in res}
            fo["shape_expectations"] = above
            if "CV1" in fo and len(above) == 2:
                # Falsification rule of docs/CROSSOVER.md.
                fo["visibility_claim_contradicted"] = bool(
                    fo["CV1"]["verdict"] == "refuted"
                    or any(v["ci95_lower_above_5pp"] for v in above.values()))
        else:
            if all(k in res for k in CV2[1]):
                m = mean_over(CV2[1], res, draws, per, pairs)
                lo, hi = PREDICTED_CV2_MEAN_PP
                fo["CV2"] = dict(m, verdict=verdict(m["ci97_5"], m["per_replicate"]),
                                 predicted_pp=[lo, hi],
                                 prediction_held=in_range(m["tau_pair_mean"], lo, hi))
        out["fields"][field] = fo
    write_json(out, args.out)
    for field, fo in out["fields"].items():
        print(f"{field}: new configurations complete = {fo['all_new_configurations_complete']}")
        for k, r in fo["curve"].items():
            print(f"  k={k:>2}  included {100 * r['rate_included']:5.1f}  excluded {100 * r['rate_excluded']:5.1f}"
                  f"  tau {100 * r['tau_pair']:+5.1f} [{100 * r['ci95'][0]:+5.1f}, {100 * r['ci95'][1]:+5.1f}]"
                  f"  c1 {100 * r['c1']:+5.1f}  delta {100 * r['delta']:+5.1f}")
        for name in ("CV1", "CV2"):
            if name in fo:
                t = fo[name]
                est = t.get("tau_pair", t.get("tau_pair_mean"))
                print(f"  {name}: {100 * est:+.1f} pp, 97.5% [{100 * t['ci97_5'][0]:+.1f}, "
                      f"{100 * t['ci97_5'][1]:+.1f}] -> {t['verdict']}")
    print(args.out)


if __name__ == "__main__":
    main()
