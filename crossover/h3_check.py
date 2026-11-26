"""H3 comparability gate: retrained M1 vs the E3b k=20 rates on the E3b 25 + 25 persons.

Reads only S1@M1_s and S2@M1_s on the E3b persons (no M2 cells, no inclusion contrast).
Compares the success rates with the E3b k=20 Wilson intervals: EMR(C) 116/150, EMR(D)
122/150. A failure blocks only comparisons with E3b numbers (docs/CROSSOVER.md).
"""
from __future__ import annotations

import argparse
import glob
import math

from crossover.common import CONFIG_DIR, TRAINING_SEEDS, load_targets, write_json

E3B = {"control": (116, 150), "trained": (122, 150)}


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", default="results/attempts")
    ap.add_argument("--targets", default=str(CONFIG_DIR / "targets.json"))
    ap.add_argument("--output", default=str(CONFIG_DIR / "h3_check.json"))
    args = ap.parse_args()
    import pandas as pd
    t = load_targets(args.targets)
    e3b_people = {p["s1"]["person_id"] for p in t["pairs"] if p["origin"] == "e3b"} | \
                 {p["s2"]["person_id"] for p in t["pairs"] if p["origin"] == "e3b"}
    out, pooled = {"per_seed": {}, "e3b_intervals": {k: wilson(*v) for k, v in E3B.items()}}, []
    for seed in TRAINING_SEEDS:
        files = glob.glob(f"{args.attempts}/crossover__XOVER__M1_s{seed}_e3b_pairs.parquet")
        if not files:
            continue
        df = pd.read_parquet(files[0])
        df = df[df.person_id.isin(e3b_people)]
        pooled.append(df)
        res = {}
        for mem in ("control", "trained"):
            g = df[df.target_membership == mem]
            lo, hi = out["e3b_intervals"][mem]
            rate = float(g.exact_match.mean()) if len(g) else None
            res[mem] = {"n": int(len(g)), "rate": rate, "inside_e3b_interval": rate is not None and lo <= rate <= hi}
        out["per_seed"][seed] = res
    if pooled:
        df = pd.concat(pooled)
        out["pooled"] = {}
        for mem in ("control", "trained"):
            g = df[df.target_membership == mem]
            lo, hi = out["e3b_intervals"][mem]
            rate = float(g.exact_match.mean())
            out["pooled"][mem] = {"n": int(len(g)), "rate": rate, "inside_e3b_interval": lo <= rate <= hi}
    out["passed"] = bool(out["per_seed"]) and all(
        r["inside_e3b_interval"] for s in out["per_seed"].values() for r in s.values())
    write_json(out, args.output)
    print(out)


if __name__ == "__main__":
    main()
