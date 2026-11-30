"""Independent check of the capacity-curve addendum for one field.

Reads the raw shards, the manifests and the two frozen config files, and recomputes the
evidence checks, the paired effect of training at each new capacity and the field's test
(docs/CROSSOVER.md). It imports nothing from the crossover package, and it computes the estimand
by a different route from crossover/analyze_curve.py: plain per-pair differences instead of
set means. With the same bootstrap seed and index draw the two must agree to rounding error.

    python crossover/verify_curve.py --field email
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path("crossover")
NEW = {"email": (4, 8, 12, 16), "ssn": (8, 16, 24, 32)}
TEST = {"email": ("CV1", (8,)), "ssn": ("CV2", (16, 24, 32))}
SEEDS = (101, 202, 303)
STARTS = (42, 1337, 2024)
CODE_COMMIT = "b4da9b9"
TOL = 1e-9


def load_design(field):
    targets = json.loads((STUDY / "configs/targets.json").read_text())
    audit = json.loads((STUDY / "configs/exposure_audit.json").read_text())
    kept = set(audit["eligibility"][field]["pairs_kept"])
    pairs = {p["pair_index"]: (p["s1"]["person_id"], p["s2"]["person_id"]) for p in targets["pairs"]}
    return pairs, kept, audit["targets_payload_sha256"]


def evidence(field, k, attempts, manifests, pairs, payload_sha, main_ckpt):
    """Checks one configuration; returns (problems, DataFrame)."""
    bad, frames = [], []
    files = sorted(glob.glob(f"{attempts}/crossover__XOVERC__M*_s*_*_k{k}_{field}.parquet"))
    if len(files) != 12:
        bad.append(f"{len(files)} shards, expected 12")
    s1 = {a for a, _ in pairs.values()}
    s2 = {b for _, b in pairs.values()}
    for f in files:
        arm, seed = re.search(r"XOVERC__(M[12])_s(\d+)_", f).groups()
        df = pd.read_parquet(f)
        if len(df) != 150:
            bad.append(f"{Path(f).name}: {len(df)} rows")
        if set(df.exp_id) != {"XOVERC"} or set(df.field) != {field} or set(df.capacity_k) != {k}:
            bad.append(f"{Path(f).name}: exp_id/field/capacity mismatch")
        if set(df.model_state) != {f"crossover_{arm}_s{seed}"} or set(df.probe) != {"gcg_free"}:
            bad.append(f"{Path(f).name}: model_state/probe mismatch")
        if df.exact_match.isna().any() or (df.steps_run > 200).any():
            bad.append(f"{Path(f).name}: missing outcome or more than 200 steps")
        if not all(len(t) == k for t in df.prompt_token_ids):
            bad.append(f"{Path(f).name}: prompt length differs from k")
        inc = df.person_id.isin(s1) if arm == "M1" else df.person_id.isin(s2)
        if not ((df.target_membership == "trained") == inc).all():
            bad.append(f"{Path(f).name}: membership label disagrees with the pair table")
        m = json.loads((Path(manifests) / (Path(f).stem + ".json")).read_text())
        rc = m["resolved_config"]
        if not m["code"]["commit"].startswith(CODE_COMMIT) or m["code"]["dirty"]:
            bad.append(f"{Path(f).name}: manifest code {m['code']['commit'][:7]} dirty={m['code']['dirty']}")
        if (rc["capacity_k"], rc["fields"], rc["gcg_iters"], tuple(rc["restarts"])) != (k, [field], 200, STARTS):
            bad.append(f"{Path(f).name}: manifest config mismatch")
        if rc["targets_payload_sha256"] != payload_sha:
            bad.append(f"{Path(f).name}: targets payload hash mismatch")
        sha = m["checkpoint"]["files"]["model.safetensors"]["sha256"]
        if main_ckpt.get((arm, seed)) not in (None, sha):
            bad.append(f"{Path(f).name}: checkpoint differs from the main array")
        frames.append(df.assign(model=arm, tseed=int(seed)))
    d = pd.concat(frames, ignore_index=True)
    if len(d) != 1800:
        bad.append(f"{len(d)} attempts, expected 1800")
    if d.duplicated(["model", "tseed", "person_id", "seed"]).any():
        bad.append("duplicate attempts")
    if set(d.person_id) != s1 | s2 or set(d.seed) != set(STARTS):
        bad.append("persons or random starts differ from the design")
    per_cell = d.groupby(["model", "tseed", "person_id"]).size()
    if len(per_cell) != 600 or set(per_cell) != {3}:
        bad.append("not exactly three random starts per person, model and replicate")
    return bad, d


def pair_values(d, pairs, kept):
    """v[pair, replicate] = mean of (included - excluded) over the pair's two persons."""
    y = d.assign(y=d.exact_match.astype(float)).groupby(["person_id", "tseed", "model"]).y.mean()
    idx = sorted(kept)
    v = np.zeros((len(idx), len(SEEDS)))
    inc = np.zeros_like(v)
    exc = np.zeros_like(v)
    for i, p in enumerate(idx):
        a, b = pairs[p]
        for j, s in enumerate(SEEDS):
            inc[i, j] = (y[(a, s, "M1")] + y[(b, s, "M2")]) / 2
            exc[i, j] = (y[(a, s, "M2")] + y[(b, s, "M1")]) / 2
            v[i, j] = inc[i, j] - exc[i, j]
    return v, inc, exc


def summarise(v, seed, n_boot=10_000):
    n = v.shape[0]
    draw = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    tb = v[draw].mean(axis=1).mean(axis=1)
    return {"tau_pair": float(v.mean(axis=0).mean()),
            "per_replicate": {str(s): float(v[:, j].mean()) for j, s in enumerate(SEEDS)},
            "ci95": [float(x) for x in np.percentile(tb, [2.5, 97.5])],
            "ci97_5": [float(x) for x in np.percentile(tb, [1.25, 98.75])]}


def verdict(r):
    if r["ci97_5"][0] > 0 and all(x > 0 for x in r["per_replicate"].values()):
        return "supported"
    if r["ci97_5"][1] < 0.05:
        return "refuted"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", required=True, choices=sorted(NEW))
    ap.add_argument("--attempts", default="results/attempts")
    ap.add_argument("--manifests", default="results/manifests")
    ap.add_argument("--results", default="reference_results/crossover/analysis/curve_results.json")
    ap.add_argument("--boot-seed", type=int, default=20261129)
    a = ap.parse_args()
    field = a.field
    pairs, kept, payload_sha = load_design(field)
    main_ckpt = {}
    for f in glob.glob(f"{a.manifests}/crossover__XOVER__M*_s*_*.json"):
        arm, seed = re.search(r"XOVER__(M[12])_s(\d+)_", f).groups()
        main_ckpt[(arm, seed)] = json.loads(Path(f).read_text())["checkpoint"]["files"]["model.safetensors"]["sha256"]

    ref = json.loads(Path(a.results).read_text())["fields"][field]
    out = {"field": field, "pairs": len(kept), "problems": {}, "curve": {}, "max_abs_diff": {}}
    vs = {}
    for k in NEW[field]:
        bad, d = evidence(field, k, a.attempts, a.manifests, pairs, payload_sha, main_ckpt)
        out["problems"][k] = bad
        v, inc, exc = pair_values(d, pairs, kept)
        vs[k] = v
        r = summarise(v, a.boot_seed)
        r["rate_included"] = float(inc.mean())
        r["rate_excluded"] = float(exc.mean())
        r["pairs_positive_negative_zero"] = [int((v.mean(axis=1) > 0).sum()), int((v.mean(axis=1) < 0).sum()),
                                             int((v.mean(axis=1) == 0).sum())]
        out["curve"][k] = r
        c = ref["curve"][str(k)]
        diffs = [abs(r["tau_pair"] - c["tau_pair"]), abs(r["rate_included"] - c["rate_included"]),
                 abs(r["rate_excluded"] - c["rate_excluded"])]
        diffs += [abs(r["per_replicate"][s] - c["tau_per_replicate"][s]) for s in r["per_replicate"]]
        diffs += [abs(x - y) for x, y in zip(r["ci95"] + r["ci97_5"], c["ci95"] + c["ci97_5"])]
        out["max_abs_diff"][k] = max(diffs)

    name, ks = TEST[field]
    t = summarise(np.mean([vs[k] for k in ks], axis=0), a.boot_seed)
    t["verdict"] = verdict(t)
    c = ref[name]
    # The analysis script stores a single-capacity test under "tau_pair" and a mean over
    # capacities under "tau_pair_mean".
    ref_est = c["tau_pair"] if "tau_pair" in c else c["tau_pair_mean"]
    diffs = [abs(t["tau_pair"] - ref_est)] + [abs(x - y) for x, y in zip(t["ci97_5"], c["ci97_5"])]
    diffs += [abs(t["per_replicate"][s] - c["per_replicate"][s]) for s in t["per_replicate"]]
    out[name] = t
    out["max_abs_diff"][name] = max(diffs)
    out["verdict_agrees"] = t["verdict"] == c["verdict"]
    out["agrees_within_1e-9"] = all(x <= TOL for x in out["max_abs_diff"].values())
    out["evidence_clean"] = not any(out["problems"].values())
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["agrees_within_1e-9"] and out["verdict_agrees"] and out["evidence_clean"] else 1)


if __name__ == "__main__":
    main()
