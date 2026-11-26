"""Preregistered analysis of the multi-k crossover addendum (docs/CROSSOVER.md).

MK1: email at k=6; MK2: SSN at k=12. tau_pair as in H1; pair-cluster bootstrap, 10,000
resamples, seed 20261126; 97.5% intervals (Bonferroni over the two tests). Supported iff the
97.5% lower bound > 0 and all three replicate tau_s > 0; refuted iff the 97.5% upper bound
< +5 pp; otherwise inconclusive. Estimates only: delta, c1, c2, per-arm rates, censored steps.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from crossover.analyze import eligibility, estimands, pair_bootstrap, person_cells
from crossover.common import ARTIFACT_DIR, CONFIG_DIR, load_json, load_targets, roles, write_json

BOOT_SEED = 20261126
N_BOOT = 10_000
REFUTE_PP = 5.0
CONFIGS = {"MK1": ("email", 6), "MK2": ("ssn", 12)}


def load(attempt_dir: str) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(f"{attempt_dir}/crossover__XOVERK__M*_s*_*.parquet")):
        stem = Path(f).stem.split("XOVERK__")[1]
        arm, rest = stem.split("_s", 1)
        frames.append(pd.read_parquet(f).assign(model=arm, tseed=int(rest.split("_")[0])))
    d = pd.concat(frames, ignore_index=True)
    d["y"] = d.exact_match.astype(float)
    return d


def q(x, lo, hi):
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def analyse(d, field, k, elig, role) -> dict:
    g = d[(d.field == field) & (d.capacity_k == k)]
    w = person_cells(g, field, elig[field], role)
    w = w[w.set.isin(["S1", "S2"])]
    est = estimands(w)
    tau_b = pair_bootstrap(w, lambda m: (((m["S1_M1"] - m["S2_M1"]) + (m["S2_M2"] - m["S1_M2"])) / 2).mean(axis=1),
                           n_boot=N_BOOT, seed=BOOT_SEED)
    del_b = pair_bootstrap(w, lambda m: (((m["S1_M1"] - m["S2_M1"]) - (m["S2_M2"] - m["S1_M2"])) / 2).mean(axis=1),
                           n_boot=N_BOOT, seed=BOOT_SEED)
    c1_b = pair_bootstrap(w, lambda m: (m["S1_M1"] - m["S2_M1"]).mean(axis=1), n_boot=N_BOOT, seed=BOOT_SEED)
    per = est["per_replicate"]
    tau = est["pooled"]["tau_pair"]
    ci975 = q(tau_b, 1.25, 98.75)
    all_pos = all(per[s]["tau_pair"] > 0 for s in per)
    if ci975[0] > 0 and all_pos:
        verdict = "supported"
    elif ci975[1] < REFUTE_PP / 100:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    # censored steps (failures = 200), included vs excluded
    gg = g.assign(steps_c=np.where(g.exact_match.astype(bool) & g.steps_to_first_success.notna(),
                                   g.steps_to_first_success.clip(upper=200), 200.0))
    ws = person_cells(gg.assign(y=-gg.steps_c), field, elig[field], role)
    ws = ws[ws.set.isin(["S1", "S2"])]
    st_b = pair_bootstrap(ws, lambda m: (((m["S1_M1"] - m["S2_M1"]) + (m["S2_M2"] - m["S1_M2"])) / 2).mean(axis=1),
                          n_boot=N_BOOT, seed=BOOT_SEED)
    inc = np.where(w.set == "S1", w.M1, w.M2)
    exc = np.where(w.set == "S1", w.M2, w.M1)
    return {"field": field, "k": k, "n_attempts": int(len(g)), "n_pairs": int(w.pair.nunique()),
            "n_persons": int(w.person_id.nunique()),
            "rate_included": float(inc.mean()), "rate_excluded": float(exc.mean()),
            "tau_pair": float(tau), "ci97_5": ci975, "ci95": q(tau_b, 2.5, 97.5),
            "tau_per_replicate": {int(s): float(per[s]["tau_pair"]) for s in per},
            "delta": float(est["pooled"]["delta"]), "delta_ci95": q(del_b, 2.5, 97.5),
            "c1": float(est["pooled"]["c1"]), "c1_ci95": q(c1_b, 2.5, 97.5),
            "c1_per_replicate": {int(s): float(per[s]["c1"]) for s in per},
            "c2": float(est["pooled"]["c2"]),
            "steps_faster_when_included": float(ws.d.groupby(ws.tseed).mean().mean()),
            "steps_ci95": q(st_b, 2.5, 97.5),
            "verdict": verdict}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", default="results/attempts")
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "analysis" / "multik_results.json"))
    ap.add_argument("--allow-partial", action="store_true", help="sanity checks only; no verdicts")
    args = ap.parse_args()
    targets = load_targets()
    role = roles(targets)
    elig = eligibility(load_json(CONFIG_DIR / "exposure_audit.json"), targets)
    d = load(args.attempts)
    if not args.allow_partial:
        assert len(d) == 3600, len(d)
    res = {"status": "preregistered addendum (docs/CROSSOVER.md)", "n_attempts": int(len(d)),
           "boot": {"n": N_BOOT, "seed": BOOT_SEED, "unit": "matched pair, all replicates kept"}}
    for name, (field, k) in CONFIGS.items():
        res[name] = analyse(d, field, k, elig, role)
    if args.allow_partial:
        for name in CONFIGS:
            res[name].pop("verdict")
        print(res)
        return
    write_json(res, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
