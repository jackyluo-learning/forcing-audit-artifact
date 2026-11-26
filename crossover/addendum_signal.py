"""Exploratory signal addendum (docs/CROSSOVER.md). Not preregistered.

  A3: continuous outcomes of the existing k=20 attempts (final_target_nll, censored steps
      to first success), contrasted included vs excluded with the main analysis's unit.
  A1/A2: likelihood contrasts from the per-document NLL table written by
      crossover/likelihood_scores.py (run on the GPU cluster against the six checkpoints).

Sign convention everywhere: d = value(excluded) - value(included); positive means
inclusion lowered the loss / the bits / the steps.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from crossover.analyze import (eligibility, load_attempts, pair_bootstrap, ci, person_cells)
from crossover.common import ARTIFACT_DIR, CONFIG_DIR, load_json, load_targets, roles, write_json

BOOT_SEED = 20261122
N_BOOT = 10_000
STEP_BUDGET = 200


def tau_stat(m):
    """tau_pair from set-mean arrays [n_boot, replicate]; cells hold -value so d = included - excluded on -value."""
    return (((m["S1_M1"] - m["S2_M1"]) + (m["S2_M2"] - m["S1_M2"])) / 2).mean(axis=1)


def contrast(w: pd.DataFrame) -> dict:
    """w: person_cells output where M1/M2 hold -value. Returns tau, CI, per-seed tau, frac d>0."""
    w = w[w.set.isin(["S1", "S2"])]
    per = {}
    for s, g in w.groupby("tseed"):
        per[int(s)] = float(g.d.mean())
    bt = pair_bootstrap(w, tau_stat, n_boot=N_BOOT, seed=BOOT_SEED)
    pm = w.groupby("person_id").d.mean()
    return {"tau": float(np.mean(list(per.values()))), "ci95": ci(bt), "per_seed": per,
            "n_persons": int(w.person_id.nunique()), "n_pairs": int(w.pair.nunique()),
            "frac_persons_d_pos": float((pm > 0).mean())}


def a3(attempts: str, elig: dict, role: dict) -> dict:
    d = load_attempts(attempts)
    steps = d.steps_to_first_success.astype(float)
    d["steps_c"] = np.where(d.exact_match.astype(bool) & steps.notna(), steps.clip(upper=STEP_BUDGET), STEP_BUDGET)
    out = {"n_attempts": int(len(d)),
           "final_target_nll_units": "as logged by the attack (mean token cross-entropy, nats)",
           "steps_censoring": f"failures set to the {STEP_BUDGET}-step budget (restricted mean)"}
    for col in ("final_target_nll", "steps_c"):
        out[col] = {}
        for field in ("ssn", "email"):
            dd = d.assign(y=-d[col].astype(float))
            w = person_cells(dd, field, elig[field], role)
            r = contrast(w)
            inc = np.where(w.set == "S1", -w.M1, -w.M2)
            exc = np.where(w.set == "S1", -w.M2, -w.M1)
            r["mean_included"], r["mean_excluded"] = float(np.mean(inc)), float(np.mean(exc))
            out[col][field] = r
    return out


def likelihood(scores: str, elig: dict, role: dict) -> dict:
    """scores parquet: person_id, field, probe in {doc,template}, model (M1/M2), tseed, nll_bits (per doc)."""
    s = pd.read_parquet(scores)
    out = {"n_rows": int(len(s))}
    for probe in sorted(s.probe.unique()):
        out[probe] = {}
        for field in ("ssn", "email"):
            g = s[(s.probe == probe) & (s.field == field)]
            g = g.groupby(["person_id", "tseed", "model"]).nll_bits.mean().reset_index()
            g = g.assign(y=-g.nll_bits, exact_match=0)
            # person_cells needs >=2 rows per cell when aggregating restarts; here one row per cell,
            # so build the wide table directly with the same columns.
            g = g[g.person_id.isin(elig[field])]
            w = g.pivot_table(index=["person_id", "tseed"], columns="model", values="y").reset_index().dropna()
            w["set"] = w.person_id.map(lambda p: role[p]["set"])
            w["pair"] = w.person_id.map(lambda p: role[p]["pair_index"])
            w["d"] = np.where(w.set == "S1", w.M1 - w.M2, w.M2 - w.M1)
            r = contrast(w)
            w2 = w[w.set.isin(["S1", "S2"])]
            inc = np.where(w2.set == "S1", -w2.M1, -w2.M2)
            exc = np.where(w2.set == "S1", -w2.M2, -w2.M1)
            r["median_bits_included"], r["median_bits_excluded"] = float(np.median(inc)), float(np.median(exc))
            r["auc_tpr"] = auc_by_model(w2)
            out[probe][field] = r
    return out


def auc_by_model(w: pd.DataFrame) -> dict:
    """Within each model: score -NLL, label included. AUC (Mann-Whitney) and TPR at 1% FPR."""
    res = {}
    for model, inc_set in (("M1", "S1"), ("M2", "S2")):
        for s, g in w.groupby("tseed"):
            sc = g[model].to_numpy()
            lab = (g.set == inc_set).to_numpy()
            pos, neg = sc[lab], sc[~lab]
            auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
            thr = np.quantile(neg, 0.99)
            res[f"{model}_s{int(s)}"] = {"auc": auc, "tpr_at_1pct_fpr": float((pos > thr).mean())}
    res["mean_auc"] = float(np.mean([v["auc"] for v in res.values()]))
    res["mean_tpr_at_1pct_fpr"] = float(np.mean([v["tpr_at_1pct_fpr"] for k, v in res.items() if k != "mean_auc"]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", default="results/attempts")
    ap.add_argument("--scores", default=None, help="likelihood_scores parquet (A1/A2)")
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "analysis" / "addendum_signal.json"))
    args = ap.parse_args()
    targets = load_targets()
    role = roles(targets)
    elig = eligibility(load_json(CONFIG_DIR / "exposure_audit.json"), targets)
    res = {"status": "exploratory (docs/CROSSOVER.md); not preregistered",
           "boot": {"n": N_BOOT, "seed": BOOT_SEED, "unit": "matched pair, all replicates kept"},
           "sign": "d = value(excluded) - value(included); positive = inclusion lowered it"}
    res["A3"] = a3(args.attempts, elig, role)
    if args.scores:
        res["A1_A2"] = likelihood(args.scores, elig, role)
    out = Path(args.out)
    if out.exists():
        prev = load_json(out)
        prev.update({k: v for k, v in res.items()})
        res = prev
    write_json(res, out)
    print(out)


if __name__ == "__main__":
    main()
