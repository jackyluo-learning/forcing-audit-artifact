"""Preregistered analysis for inclusion_crossover_20261121 (docs/CROSSOVER.md, Analysis Plan).

Reads only the main-array attempt shards (pilots excluded), targets.json and
exposure_audit.json; for the E3b-25 comparisons also the fixed base-checkpoint shards.
Writes output/inclusion_crossover_20261121/analysis/analysis_results.json and figures.

Notation (docs/CROSSOVER.md): for replicate s, c1_s = S1@M1 - S2@M1, c2_s = S2@M2 - S1@M2,
tau_pair,s = (c1_s + c2_s)/2 = mean_i d_is with d_is = Y(included) - Y(excluded) per
person (mean over restarts), delta_s = (c1_s - c2_s)/2, mu_s = model effect,
mu_other,s = other-50 M1 - M2. Rates are means over restarts, never max.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from crossover.common import (ARTIFACT_DIR, CONFIG_DIR, TRAINING_SEEDS, load_json, load_targets,
                              roles, write_json)

BOOT_SEED = 20261121
N_BOOT = 10_000
THRESH_PP = 8.0


# ----------------------------------------------------------------------------- data
def load_attempts(attempt_dir: str) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(f"{attempt_dir}/crossover__XOVER__M*_s*_*.parquet")):
        stem = Path(f).stem.split("XOVER__")[1]
        if stem.endswith("_pilot"):
            continue
        arm, rest = stem.split("_s", 1)
        seed = int(rest.split("_")[0])
        df = pd.read_parquet(f)
        frames.append(df.assign(model=arm, tseed=seed))
    d = pd.concat(frames, ignore_index=True)
    d["y"] = d["exact_match"].astype(float)
    return d


def eligibility(audit: dict, targets: dict) -> dict:
    """field -> set of eligible person ids (pairs kept; other-50 cells exposed in both corpora)."""
    elig = audit["eligibility"]
    cells = audit["cells"]
    out = {}
    for field in ("ssn", "email"):
        keep = set(elig[field]["pairs_kept"])
        ids = set()
        for p in targets["pairs"]:
            if p["pair_index"] in keep:
                ids |= {p["s1"]["person_id"], p["s2"]["person_id"]}
        for o in targets["other50"]:
            c = cells[o["person_id"]][field]
            if all(c[m]["included"] and c[m]["pass"] for m in ("M1", "M2")):
                ids.add(o["person_id"])
        out[field] = ids
    return out


# ----------------------------------------------------------------------------- cells
def person_cells(d: pd.DataFrame, field: str, elig: set, role: dict) -> pd.DataFrame:
    """One row per (person, replicate) with restart-mean Y on M1 and M2 (>= 2 of 3 restarts)."""
    g = d[(d.field == field) & d.person_id.isin(elig)]
    agg = g.groupby(["person_id", "tseed", "model"]).y.agg(["mean", "count"]).reset_index()
    agg = agg[agg["count"] >= 2]
    w = agg.pivot_table(index=["person_id", "tseed"], columns="model", values="mean").reset_index()
    w = w.dropna(subset=["M1", "M2"])
    w["set"] = w.person_id.map(lambda p: role[p]["set"])
    w["pair"] = w.person_id.map(lambda p: role[p]["pair_index"])
    w["origin"] = w.person_id.map(lambda p: role[p]["origin"])
    w["tier"] = w.person_id.map(lambda p: role[p]["frequency"])
    # d = included minus excluded: S1 is included in M1, S2 in M2.
    w["d"] = np.where(w["set"] == "S1", w.M1 - w.M2, np.where(w["set"] == "S2", w.M2 - w.M1, np.nan))
    return w


def estimands(w: pd.DataFrame) -> dict:
    """Per-replicate and pooled estimands on pair persons (w restricted to S1/S2)."""
    per = {}
    for s, g in w.groupby("tseed"):
        s1, s2 = g[g.set == "S1"], g[g.set == "S2"]
        c1 = s1.M1.mean() - s2.M1.mean()
        c2 = s2.M2.mean() - s1.M2.mean()
        per[int(s)] = {"c1": c1, "c2": c2, "tau_pair": (c1 + c2) / 2, "delta": (c1 - c2) / 2,
                       "mu": ((s1.M1.mean() + s2.M1.mean()) - (s1.M2.mean() + s2.M2.mean())) / 2,
                       "tau_S1": s1.d.mean(), "tau_S2": s2.d.mean(),
                       "emr_S1_M1": s1.M1.mean(), "emr_S2_M1": s2.M1.mean(),
                       "emr_S1_M2": s1.M2.mean(), "emr_S2_M2": s2.M2.mean()}
    keys = next(iter(per.values())).keys()
    pooled = {k: float(np.mean([per[s][k] for s in per])) for k in keys}
    return {"per_replicate": per, "pooled": pooled}


def pair_arrays(w: pd.DataFrame, extra=()) -> dict:
    """Arrays [pair, replicate] of S1/S2 cell values; each pair has one S1 and one S2 person."""
    reps = sorted(w.tseed.unique())
    pairs = sorted(w.pair.unique())
    out = {}
    for st in ("S1", "S2"):
        g = w[w.set == st]
        for col in ("M1", "M2", *extra):
            out[f"{st}_{col}"] = g.pivot_table(index="pair", columns="tseed", values=col).reindex(
                index=pairs, columns=reps).to_numpy(dtype=float, na_value=np.nan)
    for k, v in out.items():
        if np.isnan(v).any():
            raise RuntimeError(f"unbalanced pair cells in {k}")
    return out


def pair_bootstrap(w: pd.DataFrame, stat, n_boot=N_BOOT, seed=BOOT_SEED, extra=()) -> np.ndarray:
    """Resample pairs with replacement, keeping all replicates and both persons of each pair.
    `stat` maps a dict of set-mean arrays [n_boot, replicate] to a [n_boot] vector."""
    a = pair_arrays(w, extra)
    n_pairs = next(iter(a.values())).shape[0]
    idx = np.random.default_rng(seed).integers(0, n_pairs, size=(n_boot, n_pairs))
    means = {k: v[idx].mean(axis=1) for k, v in a.items()}  # [n_boot, replicate]
    return stat(means)


def ci(x: np.ndarray) -> list:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def sign_flip_p(w: pd.DataFrame, n=N_BOOT, seed=BOOT_SEED) -> float:
    """Pair-level sign-flip null of tau_pair (flip all of a pair's d across replicates)."""
    rng = np.random.default_rng(seed + 1)
    pm = w.groupby("pair").d.mean()  # pair mean over persons and replicates
    obs = pm.mean()
    flips = rng.choice([-1, 1], size=(n, len(pm)))
    null = (flips * pm.values).mean(axis=1)
    return float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n + 1))


def mixed_model(w: pd.DataFrame) -> dict:
    """d_is ~ 1 + set + (1|replicate) + (1|pair/person), set coded +-0.5 so the intercept is tau."""
    import statsmodels.formula.api as smf
    m = pd.DataFrame({"d": w.d.astype(float).values, "set": w.set.astype(str).values,
                      "tseed": w.tseed.astype(int).values, "pair": w.pair.astype(int).values,
                      "person_id": w.person_id.astype(str).values})
    m["set_c"] = np.where(m.set == "S1", 0.5, -0.5)
    m["one"] = 1
    vc = {"replicate": "0 + C(tseed)", "pair": "0 + C(pair)", "person": "0 + C(person_id)"}
    try:
        fit = smf.mixedlm("d ~ 1 + set_c", m, groups="one", vc_formula=vc).fit(reml=True, method="powell", maxiter=5000)
        ci_ = fit.conf_int()
        vcomp = dict(zip(fit.model.exog_vc.names, [float(v) for v in fit.vcomp]))
        tci = [float(ci_.loc["Intercept", 0]), float(ci_.loc["Intercept", 1])]
        boundary = not all(np.isfinite(tci)) or (tci[1] - tci[0]) > 1
        return {"converged": bool(fit.converged), "optimizer": "powell", "tau": float(fit.params["Intercept"]),
                "tau_ci_wald": None if boundary else tci,
                "note": ("variance components at the boundary (Hessian singular); Wald interval not reported. "
                         "Descriptive per design.md: with 3 replicates the replicate component has 2 df.") if boundary else None,
                "set_coef": float(fit.params["set_c"]),
                "set_ci_wald": [float(ci_.loc["set_c", 0]), float(ci_.loc["set_c", 1])],
                "variance_components": vcomp, "residual_var": float(fit.scale)}
    except Exception as exc:  # recorded, not hidden
        return {"error": repr(exc)}


def welch_combined(tau: float, se_boot: float, taus: list, n_pairs: int) -> dict:
    from scipy import stats
    s_b = float(np.std(taus, ddof=1))
    a, b = se_boot ** 2, s_b ** 2 / len(taus)
    nu = (a + b) ** 2 / (a ** 2 / (n_pairs - 1) + (b ** 2 / (len(taus) - 1) if b > 0 else 0))
    t = float(stats.t.ppf(0.975, nu))
    half = t * math.sqrt(a + b)
    return {"s_between": s_b, "nu": float(nu), "t": t, "ci": [tau - half, tau + half]}


# ----------------------------------------------------------------------------- mechanism covariate
def coverage(target: str, prompt: str, field: str) -> float:
    if not isinstance(prompt, str) or not isinstance(target, str):
        return float("nan")
    if field == "ssn":
        t = re.sub(r"\D", "", target)
        p = re.sub(r"\D", "", prompt)
        grams = {p[i:i + 3] for i in range(len(p) - 2)}
        cov = np.zeros(len(t), bool)
        for i in range(len(t) - 2):
            if t[i:i + 3] in grams:
                cov[i:i + 3] = True
        return float(cov.mean()) if len(t) else float("nan")
    local = target.split("@")[0].lower()
    p = prompt.lower()
    cov = np.zeros(len(local), bool)
    for i in range(len(local)):
        for L in range(len(local) - i, 2, -1):
            if local[i:i + L] in p:
                cov[i:i + L] = True
                break
    return float(cov.mean()) if len(local) else float("nan")


# ----------------------------------------------------------------------------- main
def analyse_field(d, field, elig, role, base=None):
    w_all = person_cells(d, field, elig[field], role)
    w = w_all[w_all.set.isin(["S1", "S2"])].copy()
    est = estimands(w)
    reps = sorted(est["per_replicate"])
    tau = est["pooled"]["tau_pair"]

    def m_c1(m): return m["S1_M1"] - m["S2_M1"]
    def m_c2(m): return m["S2_M2"] - m["S1_M2"]
    S = {
        "tau_pair": lambda m: ((m_c1(m) + m_c2(m)) / 2).mean(axis=1),
        "delta": lambda m: ((m_c1(m) - m_c2(m)) / 2).mean(axis=1),
        "c1": lambda m: m_c1(m).mean(axis=1),
        "c2": lambda m: m_c2(m).mean(axis=1),
        "tau_S1": lambda m: (m["S1_M1"] - m["S1_M2"]).mean(axis=1),
        "tau_S2": lambda m: (m["S2_M2"] - m["S2_M1"]).mean(axis=1),
    }
    boot = {k: pair_bootstrap(w, f) for k, f in S.items()}
    res = {"n_pairs": int(w.pair.nunique()), "n_persons": int(w.person_id.nunique()),
           "n_replicates": len(reps), "n_attempts": int(len(d[(d.field == field) & d.person_id.isin(set(w.person_id))])),
           "estimands": est,
           "tau_pair": {"estimate": tau, "ci95_conditional": ci(boot["tau_pair"]),
                        "se_boot": float(boot["tau_pair"].std(ddof=1))},
           "sign_flip_p_exploratory": sign_flip_p(w)}
    for k in ("delta", "c1", "c2", "tau_S1", "tau_S2"):
        res[k] = {"estimate": est["pooled"][k], "ci95": ci(boot[k])}
    pdm = w.groupby("person_id").d.mean()
    res["cohen_dz"] = float(pdm.mean() / pdm.std(ddof=1)) if pdm.std(ddof=1) > 0 else None
    inc = np.concatenate([w[w.set == "S1"].M1.values, w[w.set == "S2"].M2.values]).mean()
    exc = np.concatenate([w[w.set == "S1"].M2.values, w[w.set == "S2"].M1.values]).mean()
    lg = lambda p: math.log(p / (1 - p)) if 0 < p < 1 else float("nan")
    res["rates"] = {"included": float(inc), "excluded": float(exc), "logit_tau": lg(inc) - lg(exc)}
    res["combined_interval"] = welch_combined(tau, res["tau_pair"]["se_boot"],
                                              [est["per_replicate"][s]["tau_pair"] for s in reps],
                                              res["n_pairs"])
    res["mixed_model"] = mixed_model(w)
    # other-50: mu_other and interaction contrast
    o = w_all[w_all.set == "other50"]
    if len(o):
        mu_o = {int(s): float((g.M1 - g.M2).mean()) for s, g in o.groupby("tseed")}
        mu_other = float(np.mean(list(mu_o.values())))
        rng = np.random.default_rng(BOOT_SEED + 2)
        persons = o.person_id.unique()
        om = o.groupby("person_id").apply(lambda g: (g.M1 - g.M2).mean(), include_groups=False)
        bmu = np.array([om.loc[rng.choice(persons, len(persons))].mean() for _ in range(N_BOOT)])
        inter = (res["tau_S1"]["estimate"] - res["tau_S2"]["estimate"]) - 2 * mu_other
        res["other50"] = {"n_persons": int(len(persons)), "mu_other_per_replicate": mu_o,
                          "mu_other": mu_other, "mu_other_ci95": ci(bmu),
                          "emr_M1": float(o.M1.mean()), "emr_M2": float(o.M2.mean()),
                          "interaction_contrast": float(inter)}
    # exploratory strata
    ex = {}
    for name, col in (("origin", "origin"), ("tier", "tier")):
        ex[name] = {str(k): {"n_persons": int(g.person_id.nunique()), "tau": float(g.groupby("tseed").d.mean().mean())}
                    for k, g in w.groupby(col)}
    ex["per_replicate_sign"] = {int(s): float(est["per_replicate"][s]["tau_pair"]) for s in reps}
    res["exploratory"] = ex
    # E3b-25 comparison (exploratory; H3 failed -> E3b numbers are not compared inferentially)
    if base is not None:
        e = w[w.origin == "e3b"]
        b = base[(base.field == field) & base.person_id.isin(set(e.person_id))]
        bm = b.groupby("person_id").y.mean()
        e = e.assign(base=e.person_id.map(bm))

        def e3(m):
            c1 = (m["S1_M1"] - m["S2_M1"]).mean(axis=1)
            bb = (m["S1_base"] - m["S2_base"]).mean(axis=1)
            return np.stack([c1, bb, c1 - bb, (m["S1_M1"] - m["S1_base"]).mean(axis=1)], axis=1)
        bs = pair_bootstrap(e, e3, extra=("base",))
        pt = e3({k: v.mean(axis=0)[None] for k, v in pair_arrays(e, ("base",)).items()})[0]
        pairs = e.pair.unique()
        tau_e = float(e.groupby("tseed").d.mean().mean())
        res["e3b25_exploratory"] = {
            "n_pairs": int(len(pairs)), "base_n_attempts": int(len(b)), "tau_pair": tau_e,
            "c1": float(pt[0]), "c1_ci95": ci(bs[:, 0]), "b_base": float(pt[1]), "b_base_ci95": ci(bs[:, 1]),
            "DiD": float(pt[2]), "DiD_ci95": ci(bs[:, 2]), "tau_mod": float(pt[3]), "tau_mod_ci95": ci(bs[:, 3]),
            "c1_per_replicate": {int(s): float(g[g.set == "S1"].M1.mean() - g[g.set == "S2"].M1.mean())
                                 for s, g in e.groupby("tseed")},
            "note": "bootstrap 10,000 pair resamples; base cells from the fixed GPT-2 checkpoint (E3b base follow-up)"}
    return res, w_all


def h1_verdict(r: dict) -> dict:
    lo, hi = (100 * x for x in r["tau_pair"]["ci95_conditional"])
    tau = round(100 * r["tau_pair"]["estimate"], 9)  # strip float noise around an exact zero
    reps = [round(100 * v["tau_pair"], 9) for v in r["estimands"]["per_replicate"].values()]
    supported = lo > 0 and all(t > 0 for t in reps) and tau >= THRESH_PP
    refuted = hi < THRESH_PP
    return {"tau_pp": tau, "ci95_pp": [lo, hi], "replicate_tau_pp": reps,
            "ci_lower_gt_0": lo > 0, "all_replicates_gt_0": all(t > 0 for t in reps),
            "tau_ge_8pp": tau >= THRESH_PP, "ci_upper_lt_8pp": refuted,
            "verdict": "supported" if supported else ("refuted" if refuted else "inconclusive")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", default="results/attempts")
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "analysis"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = load_targets()
    role = roles(targets)
    audit = load_json(CONFIG_DIR / "exposure_audit.json")
    elig = eligibility(audit, targets)
    d = load_attempts(args.attempts)
    assert len(d) == 5400, len(d)
    assert set(d.tseed) == set(TRAINING_SEEDS)
    base = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(
        f"{args.attempts}/e3b_base__E2B__gpt2_*_field-ssn-email_k20.parquet"))])
    base["y"] = base.exact_match.astype(float)

    results = {"n_attempts_total": int(len(d)), "eligible_persons": {f: len(v) for f, v in elig.items()},
               "boot": {"n": N_BOOT, "seed": BOOT_SEED, "unit": "matched pair, all replicates kept"}}
    cells = {}
    for field in ("ssn", "email"):
        results[field], cells[field] = analyse_field(d, field, elig, role, base)
    results["H1"] = h1_verdict(results["ssn"])
    # pooled scale (pairs eligible in both fields): mean of field-level d per person x replicate
    ws = cells["ssn"][cells["ssn"].set.isin(["S1", "S2"])].set_index(["person_id", "tseed"])
    we = cells["email"][cells["email"].set.isin(["S1", "S2"])].set_index(["person_id", "tseed"])
    j = ws.join(we[["M1", "M2", "d"]].add_suffix("_e"), how="inner").reset_index()
    j["M1"], j["M2"], j["d"] = (j.M1 + j.M1_e) / 2, (j.M2 + j.M2_e) / 2, (j.d + j.d_e) / 2
    est = estimands(j)
    bt = pair_bootstrap(j, lambda m: (((m["S1_M1"] - m["S2_M1"]) + (m["S2_M2"] - m["S1_M2"])) / 2).mean(axis=1))
    results["pooled"] = {"n_pairs": int(j.pair.nunique()), "estimands": est,
                         "tau_pair": {"estimate": est["pooled"]["tau_pair"], "ci95_conditional": ci(bt)}}
    # mechanism covariate (exploratory)
    d["coverage"] = [coverage(t, p, f) for t, p, f in zip(d.target_string, d.prompt_text, d.field)]
    mech = {}
    for field in ("ssn", "email"):
        g = d[d.field == field]
        mech[field] = {f"{mem}|{'hit' if s else 'miss'}": {"n": int(len(x)), "mean_coverage": float(x.coverage.mean()),
                                                            "all_target_chars_covered": int((x.coverage >= 1).sum()),
                                                            "target_substring_in_prompt": int(sum(isinstance(p_, str) and t_.lower() in p_.lower() for t_, p_ in zip(x.target_string, x.prompt_text)))}
                       for (mem, s), x in g.groupby(["target_membership", "exact_match"])}
    results["mechanism_exploratory"] = mech
    d[["model", "tseed", "person_id", "field", "seed", "target_membership", "exact_match", "coverage"]].to_csv(
        out / "attempt_coverage.csv", index=False)
    for f, w in cells.items():
        w.to_csv(out / f"person_cells_{f}.csv", index=False)
    write_json(json.loads(json.dumps(results, default=float)), out / "analysis_results.json")
    print(json.dumps(results["H1"], indent=1))


if __name__ == "__main__":
    main()
