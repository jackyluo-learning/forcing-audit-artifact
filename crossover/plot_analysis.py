"""Figures for the crossover analysis, read from analysis_results.json and the person-cell CSVs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crossover.common import ARTIFACT_DIR

A = ARTIFACT_DIR / "analysis"
FIG = ARTIFACT_DIR / "figures"
INK, MUTED, ACCENT, ACCENT2 = "#1f2933", "#7b8794", "#2f6fb0", "#c2571a"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    r = json.loads((A / "analysis_results.json").read_text())
    s = r["ssn"]
    pp = lambda x: 100 * x

    # Figure 1: SSN estimands with conditional 95% CIs, replicate dots, the +8 pp line.
    rows = [("τ_pair (H1)", "tau_pair", "ci95_conditional"), ("c1 = D−C on M1", "c1", "ci95"),
            ("c2 = D−C on M2", "c2", "ci95"), ("δ (set imbalance, Q2)", "delta", "ci95")]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, (lab, key, cik) in enumerate(rows):
        y = len(rows) - 1 - i
        est, (lo, hi) = pp(s[key]["estimate"]), [pp(v) for v in s[key][cik]]
        col = ACCENT if key == "tau_pair" else INK
        ax.plot([lo, hi], [y, y], color=col, lw=2.2 if key == "tau_pair" else 1.4, solid_capstyle="round")
        ax.plot(est, y, "o", color=col, ms=7 if key == "tau_pair" else 5, zorder=3)
        reps = [pp(v[key]) for v in s["estimands"]["per_replicate"].values()]
        ax.plot(reps, [y + 0.22] * len(reps), "|", color=MUTED, ms=8, mew=1.5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axvline(8, color=ACCENT2, lw=1, ls="--")
    ax.text(8.3, len(rows) - 0.55, "+8 pp practical size", color=ACCENT2, fontsize=8, va="top")
    ax.set_yticks(range(len(rows)), [lab for lab, *_ in rows][::-1], fontsize=9)
    ax.set_xlabel("percentage points (SSN, k = 20)", fontsize=9)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_ssn_estimands.png", dpi=200)
    fig.savefig(FIG / "fig1_ssn_estimands.pdf")
    plt.close(fig)

    # Figure 2: person-level d (mean over replicates) by set, SSN.
    w = pd.read_csv(A / "person_cells_ssn.csv")
    w = w[w.set.isin(["S1", "S2"])]
    pdm = w.groupby(["person_id", "set"]).d.mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    rng = np.random.default_rng(0)
    for j, st in enumerate(("S1", "S2")):
        v = pp(pdm[pdm.set == st].d.values)
        ax.scatter(v + rng.uniform(-1.2, 1.2, len(v)), np.full(len(v), j) + rng.uniform(-0.18, 0.18, len(v)),
                   s=12, color=ACCENT if st == "S1" else INK, alpha=0.6, lw=0)
        ax.plot(v.mean(), j, "D", color=ACCENT2, ms=7, zorder=3)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks([0, 1], ["S1 (in M1)", "S2 (in M2)"], fontsize=9)
    ax.set_xlabel("d = included − excluded, mean over 3 replicates × 3 restarts (pp)", fontsize=9)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_ssn_person_d.png", dpi=200)
    fig.savefig(FIG / "fig2_ssn_person_d.pdf")
    plt.close(fig)
    print(sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
