"""Single-writer merge of crossover training and attack manifests into results.json.

One ledger row per training task (results/manifests/crossover__train__<tag>.json) and
per attack task (results/manifests/crossover__XOVER__<tag>_<block>.json + its parquet
shard). Rows are appended only for tasks not yet in the ledger (dedupe on run_id);
existing rows are never edited. Metrics are raw counts read from the shard: no contrast,
no test (that is the analysis stage).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from crossover.common import FIELDS, RESTARTS, STUDY_DIR, STUDY_ID, sha256_file, write_json


def run_id(config_sha: str, seed: int) -> str:
    return f"{STUDY_ID}__{config_sha[:8]}__s{seed}"


def finite(x):
    """NaN/inf -> None so the ledger stays strict JSON."""
    return None if isinstance(x, float) and (math.isnan(x) or math.isinf(x)) else x


def iso(ts) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat() if ts else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifests", default="results/manifests")
    ap.add_argument("--attempts", default="results/attempts")
    ap.add_argument("--ledger", default=str(STUDY_DIR / "results.json"))
    args = ap.parse_args()
    import pandas as pd

    ledger = json.loads(Path(args.ledger).read_text())
    have = {r["run_id"] for r in ledger["runs"]}
    new_rows = []

    for path in sorted(glob.glob(os.path.join(args.manifests, "crossover__train__*.json"))):
        m = json.loads(Path(path).read_text())
        rid = run_id(m["config_sha256"], m["seed"])
        if rid in have:
            continue
        acc = m.get("accelerator") or {}
        losses = m["train_meta"].get("group_eval_losses", {})
        new_rows.append({
            "run_id": rid, "arm": f"train_{m['arm']}" + ("_repro" if m["repro"] else ""),
            "seed": m["seed"], "run_status": "completed",
            "task_id": "phase-2-task-1", "phase": "repro" if m["repro"] else "pilot",
            "config_hash": m["config_sha256"], "code_commit": m["code"]["commit"],
            "code_dirty": m["code"]["dirty"], "dataset_version": m["resolved_config"]["corpus_sha256"],
            "metrics": {"final_train_loss": finite(m["train_meta"].get("final_loss")),
                        "pii_eval_loss_last": finite((m["train_meta"].get("pii_eval_losses") or [None])[-1]),
                        **{f"held_in_loss_{k}": finite((v or [None])[-1]) for k, v in losses.items()},
                        "shuffle_order_sha256": m["train_meta"].get("shuffle_order_sha256")},
            "wall_clock_s": m["wall_clock_s"], "accelerator_type": acc.get("name"),
            "accelerator_count": 1, "accelerator_hours": m["wall_clock_s"] / 3600, "est_cost_usd": 0,
            "tuning_trials": 0,
            "artifacts": [{"path": f"models/crossover/{m['tag']}", "role": "checkpoint",
                           "bytes": m["checkpoint"]["bytes"]}],
            "notes": f"tag={m['tag']}; slurm={m.get('slurm_job_id')}",
            "started_at": iso(None) or datetime.now(timezone.utc).isoformat(),
        })

    for path in sorted(glob.glob(os.path.join(args.manifests, "crossover__XOVER__*.json"))):
        m = json.loads(Path(path).read_text())
        cfg = m["resolved_config"]
        seed = int(cfg["model"].split("_s")[1].split("_")[0])
        rid = run_id(m["config_sha256"], seed)
        if rid in have:
            continue
        shard = os.path.join(args.attempts, f"{m['stem']}.parquet")
        expected = len(cfg["persons"]) * len(FIELDS) * len(cfg["restarts"])
        if not os.path.exists(shard):
            n, status, metrics, art = 0, "failed", {}, []
        else:
            df = pd.read_parquet(shard)
            n = len(df)
            status = "completed" if n == expected else "preempted"
            metrics = {"n_attempts": n, "n_expected": expected,
                       "wall_clock_attempts_s": float(df["wallclock_s"].sum())}
            for (mem, field), g in df.groupby(["target_membership", "field"]):
                metrics[f"n_success_{mem}_{field}"] = int(g["exact_match"].sum())
                metrics[f"n_{mem}_{field}"] = int(len(g))
            art = [{"path": shard, "role": "predictions", "bytes": os.path.getsize(shard),
                    "sha256": sha256_file(shard)}]
        wall = metrics.get("wall_clock_attempts_s", 0.0)
        acc = m.get("accelerator") or {}
        new_rows.append({
            "run_id": rid, "arm": f"{cfg['model']}:{cfg['block']}", "seed": seed,
            "run_status": status, "task_id": "phase-2-task-2" if cfg["stage"] == "pilot" else "phase-3",
            "phase": "pilot" if cfg["stage"] == "pilot" else "main",
            "config_hash": m["config_sha256"], "code_commit": m["code"]["commit"],
            "code_dirty": m["code"]["dirty"], "dataset_version": cfg["targets_payload_sha256"],
            "metrics": metrics, "wall_clock_s": wall, "accelerator_type": acc.get("name"),
            "accelerator_count": 1, "accelerator_hours": wall / 3600, "est_cost_usd": 0,
            "tuning_trials": 0, "artifacts": art,
            "notes": f"{n}/{expected} attempts; slurm={m.get('slurm_job_id')}",
            "started_at": iso(m.get("started_at")) or datetime.now(timezone.utc).isoformat(),
        })

    ledger["runs"].extend(new_rows)
    ids = [r["run_id"] for r in ledger["runs"]]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate run_id after merge")
    commits = {r["code_commit"] for r in ledger["runs"] if r["phase"] in ("main",)}
    write_json(ledger, args.ledger)
    print(f"appended {len(new_rows)} rows; ledger now {len(ledger['runs'])}; main-phase commits {commits}")


if __name__ == "__main__":
    main()
