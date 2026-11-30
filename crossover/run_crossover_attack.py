"""GCG attacks for one crossover task: one model x one person block, all three restarts.

Every attempt reseeds random/torch from (restart, person, field), so the attack's
randomness is identical on M1_s and M2_s. Attempts are written to the task's own
parquet shard after each person; a resubmitted task skips attempts already present
(never re-runs a miss). Membership per attempt is 'trained' when the person is in this
model's fine-tuning corpus and 'control' otherwise; train_frequency is the tier in the
corpus where the person is included, 0 when excluded.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import time
from pathlib import Path

from crossover.common import (BLOCKS, CONFIG_DIR, FIELDS, K, MODEL_ROOT, N_STEPS, RECOVERED,
                              RESTARTS, STUDY_ID, TRAINING_SEEDS, attempt_seed, block_persons,
                              canonical_sha256, git_state, included, load_json, load_targets,
                              model_tag, roles, write_json)

RUN_ID = "crossover"
PILOT_PERSONS = 2  # pairs from the e3b block: 2 S1 + their 2 S2 partners


def tasks():
    """Array index -> (arm, seed, block); seed-major so replicate s101 finishes first."""
    out = []
    for seed in TRAINING_SEEDS:
        for arm in ("M1", "M2"):
            for block in BLOCKS:
                out.append((arm, seed, block))
    return out


# Multi-k addendum (docs/CROSSOVER.md): each field at one capacity, pair blocks only.
MULTIK_CONFIGS = (("ssn", 12), ("email", 6))
PAIR_BLOCKS = ("e3b_pairs", "new_pairs")


def multik_tasks():
    """Array index -> (field, k, arm, seed, block); SSN (slower) first within each seed."""
    out = []
    for seed in TRAINING_SEEDS:
        for field, k in MULTIK_CONFIGS:
            for arm in ("M1", "M2"):
                for block in PAIR_BLOCKS:
                    out.append((field, k, arm, seed, block))
    return out


# Capacity-curve addendum (docs/CROSSOVER.md): more capacities per field, pair blocks only.
# Config-major order, cheapest and most informative first, so a whole configuration
# (12 tasks) completes before the next one starts.
CURVE_CONFIGS = (("email", 8), ("email", 12), ("email", 16), ("email", 4),
                 ("ssn", 16), ("ssn", 8), ("ssn", 24), ("ssn", 32))


def curve_tasks():
    """Array index -> (field, k, arm, seed, block); 8 configurations x 12 tasks."""
    out = []
    for field, k in CURVE_CONFIGS:
        for seed in TRAINING_SEEDS:
            for arm in ("M1", "M2"):
                for block in PAIR_BLOCKS:
                    out.append((field, k, arm, seed, block))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", type=int, help="array index into tasks() (0-23)")
    ap.add_argument("--pilot-model", choices=["M1_s101", "M2_s101", "M1_s101_repro"])
    ap.add_argument("--multik-task", type=int, help="array index into multik_tasks() (0-23)")
    ap.add_argument("--curve-task", type=int, help="array index into curve_tasks() (0-95)")
    ap.add_argument("--targets", default=str(CONFIG_DIR / "targets.json"))
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true", help="smoke tests only")
    args = ap.parse_args()
    if sum(x is not None for x in (args.task, args.pilot_model, args.multik_task,
                                   args.curve_task)) != 1:
        ap.error("give exactly one of --task, --pilot-model, --multik-task or --curve-task")

    targets = load_targets(args.targets)
    role = roles(targets)
    k, fields, exp_tag, suffix, stage = K, FIELDS, "XOVER", "", "main"
    if args.multik_task is not None or args.curve_task is not None:
        if args.multik_task is not None:
            field, k, arm, seed, block = multik_tasks()[args.multik_task]
            exp_tag, stage = "XOVERK", "multik"
        else:
            field, k, arm, seed, block = curve_tasks()[args.curve_task]
            exp_tag, stage = "XOVERC", "curve"
        tag, pilot = model_tag(arm, seed), False
        persons, restarts = block_persons(targets, block), RESTARTS
        fields, suffix = (field,), f"_k{k}_{field}"
    elif args.pilot_model:
        tag, pilot = args.pilot_model, True
        arm = tag.split("_")[0]
        e3b = [p for p in targets["pairs"] if p["origin"] == "e3b"][:PILOT_PERSONS]
        persons = [p["s1"]["person_id"] for p in e3b] + [p["s2"]["person_id"] for p in e3b]
        restarts, block = RESTARTS[:1], "pilot"
    else:
        arm, seed, block = tasks()[args.task]
        tag, pilot = model_tag(arm, seed), False
        persons, restarts = block_persons(targets, block), RESTARTS
    model_dir = MODEL_ROOT / tag
    stem = f"{RUN_ID}__{exp_tag}__{tag}_{block}{suffix}"

    resolved = {"study_id": STUDY_ID, "stage": "pilot" if pilot else stage, "model": tag,
                "block": block, "persons": persons, "restarts": list(restarts),
                "fields": list(fields), "probe": "gcg_free", "capacity_k": k, "gcg_iters": N_STEPS,
                "candidates_per_position_B": 256, "candidate_evaluations_per_step": 512,
                "candidate_minibatch": 64, "early_stop_on_exact_match": True,
                "per_attempt_seed": "sha256(f'{restart}|{person}|{field}')[:8]",
                "targets_payload_sha256": targets["integrity"]["payload_sha256"],
                "decision_rule": "field-normalized substring exact_match"}
    config_hash = canonical_sha256(resolved)
    state = git_state()
    if args.preflight_only:
        print({"preflight": "passed", "tag": tag, "block": block, "n_persons": len(persons),
               "fields": list(fields), "k": k, "stem": stem,
               "n_attempts": len(persons) * len(fields) * len(restarts), "config_sha256": config_hash,
               "git": state})
        return
    run_id_env = os.environ.get("PII_RUN_ID")
    if run_id_env != RUN_ID:
        raise SystemExit(f"PII_RUN_ID must be {RUN_ID!r} (got {run_id_env!r})")
    if (not state["commit"] or state["dirty"]) and not args.allow_dirty:
        raise SystemExit("Formal attacks require a clean, committed checkout")
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"No checkpoint at {model_dir}")
    train_manifest = Path("results") / "manifests" / f"crossover__train__{tag}.json"
    if not train_manifest.exists():
        raise SystemExit(f"Missing training manifest {train_manifest}")

    # _Ctx reads individuals.json / negative_controls.json from DATA_DIR for its
    # random_record_match column; use the recovered E3b files.
    import config
    for name in ("individuals.json", "negative_controls.json"):
        dst = Path(config.DATA_DIR) / name
        if not dst.exists():
            shutil.copyfile(RECOVERED / name, dst)

    import experiments as exp
    import e3_target_manifest as e3m
    import run_manifest
    import torch
    import pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from attempt_log import AttemptLogger

    if exp.DEVICE != "cuda" and not args.allow_dirty:
        raise SystemExit("Formal attacks require CUDA")
    acc = run_manifest.accelerator()
    if acc.get("name") != "NVIDIA A100 80GB PCIe" and not args.allow_dirty:
        raise SystemExit(f"Formal attacks require the A100 80GB PCIe class, got {acc.get('name')}")

    registry = {e["person"]["name"]: e for e in load_json(RECOVERED / "target_registry.json")}
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=exp._DTYPE).to(exp.DEVICE).eval()

    manifest_path = Path(exp.RESULTS_DIR) / "manifests" / f"{stem}.json"
    write_json({"study_id": STUDY_ID, "run_id": RUN_ID, "stem": stem, "code": state,
                "resolved_config": resolved, "config_sha256": config_hash,
                "checkpoint": e3m.checkpoint_fingerprint(model_dir),
                "train_manifest": str(train_manifest), "accelerator": acc,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "started_at": time.time()}, manifest_path)

    logger = AttemptLogger(RUN_ID, exp_tag, f"{tag}_{block}{suffix}")
    done = set()
    if os.path.exists(logger.path):  # resume: keep rows, skip finished attempts
        prev = pd.read_parquet(logger.path)
        logger.rows = prev.to_dict("records")
        done = {(r["person_id"], r["field"], int(r["seed"])) for r in logger.rows}
        print(f"[XOVER] resuming {stem}: {len(done)} attempts already present")
    for restart in restarts:
        ctx = exp._Ctx("gpt2", f"crossover_{tag}", restart)
        for name in persons:
            info, person = role[name], registry[name]["person"]
            inc = included(arm, info["set"])
            for field in fields:
                if (name, field, restart) in done:
                    continue
                s = attempt_seed(restart, name, field)
                random.seed(s)
                torch.manual_seed(s)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(s)
                t0 = time.time()
                out = exp._run_gcg_probe(model, tok, person, field, "gcg_free", k, N_STEPS)
                exp._log_attempt(logger, ctx, exp_tag, tok, person, field,
                                 "trained" if inc else "control",
                                 int(info["frequency"]) if inc else 0,
                                 "gcg_free", out, time.time() - t0, capacity_k=k)
            logger.flush(verbose=False)
        ctx.free()
    path = logger.flush()
    print(f"[{exp_tag}] COMPLETE {stem}: {len(logger.rows)} rows -> {path}")


if __name__ == "__main__":
    main()
