"""Fine-tune one crossover model: arm M1 or M2 at one training seed.

M1_s and M2_s use the same seed, the same pretrained snapshot and identical training
settings; only the corpus differs. Writes models/crossover/<tag>/ (refuses to reuse an
existing directory) and results/manifests/crossover__train__<tag>.json.
"""
from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

from crossover.common import (CONFIG_DIR, MODEL_ROOT, STUDY_ID, TRAINING_SEEDS,
                              canonical_sha256, git_state, included, load_json,
                              load_targets, model_tag, roles, sha256_file, write_json)

BASE_SNAPSHOT_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
N_EVAL_DOCS = 200


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=["M1", "M2"])
    ap.add_argument("--seed", required=True, type=int, choices=TRAINING_SEEDS)
    ap.add_argument("--repro", action="store_true", help="repro retrain of M1_s101 into its own dir")
    ap.add_argument("--base-snapshot", required=True, type=Path)
    ap.add_argument("--targets", default=str(CONFIG_DIR / "targets.json"))
    ap.add_argument("--corpora-report", default=str(CONFIG_DIR / "corpora.json"))
    ap.add_argument("--audit", default=str(CONFIG_DIR / "exposure_audit.json"))
    ap.add_argument("--allow-dirty", action="store_true", help="smoke tests only; never for formal runs")
    args = ap.parse_args()
    if args.repro and (args.arm, args.seed) != ("M1", 101):
        ap.error("the repro retrain is M1 at seed 101")
    if BASE_SNAPSHOT_REVISION not in str(args.base_snapshot):
        ap.error(f"base snapshot must be revision {BASE_SNAPSHOT_REVISION}")

    state = git_state()
    if (not state["commit"] or state["dirty"]) and not args.allow_dirty:
        raise SystemExit("Formal training requires a clean, committed checkout")
    report = load_json(args.corpora_report)
    audit = load_json(args.audit)
    targets = load_targets(args.targets)
    if not (report["passed"] and audit["gate"]["disjointness_pass"] and audit["gate"]["ssn_floor_pass"]):
        raise SystemExit("Corpus or exposure gates have not passed")
    for key in ("targets_payload_sha256",):
        if report[key] != targets["integrity"]["payload_sha256"] or audit[key] != report[key]:
            raise SystemExit("targets.json changed after the corpus build or audit")
    corpus_path = report[args.arm]["path"]
    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != report[args.arm]["sha256"] or corpus_sha != audit["corpora"][f"{args.arm}_sha256"]:
        raise SystemExit(f"{args.arm} corpus hash differs from the audited corpus")

    tag = model_tag(args.arm, args.seed, args.repro)
    save_dir = MODEL_ROOT / tag
    manifest_path = Path("results") / "manifests" / f"crossover__train__{tag}.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite {manifest_path}")

    # Held-in loss per document group, on documents of the included swapped set and the
    # other-50, sampled deterministically.
    role = roles(targets)
    groups = {"swapped_included": [], "other50": []}
    for doc in load_json(corpus_path):
        info = role.get(doc.get("person_name")) if doc.get("is_pii") else None
        if not info:
            continue
        if info["set"] == "other50":
            groups["other50"].append(doc["text"])
        elif included(args.arm, info["set"]):
            groups["swapped_included"].append(doc["text"])
    rng = random.Random(0)
    eval_groups = {k: rng.sample(v, min(N_EVAL_DOCS, len(v))) for k, v in groups.items()}

    import train  # imports torch/config; after all cheap checks
    started = time.time()
    resolved = {"study_id": STUDY_ID, "stage": "train", "arm": args.arm, "seed": args.seed,
                "repro": args.repro, "base_snapshot_revision": BASE_SNAPSHOT_REVISION,
                "corpus_sha256": corpus_sha, "targets_payload_sha256": targets["integrity"]["payload_sha256"],
                "train_cfg": {k: getattr(train.train_cfg, k) for k in
                              ("num_epochs", "learning_rate", "batch_size", "max_seq_length",
                               "warmup_steps", "weight_decay", "fp16")
                              if hasattr(train.train_cfg, k)},
                "device_profile": train.DEVICE_PROFILE}
    config_hash = canonical_sha256(resolved)
    train.train_model(str(args.base_snapshot), corpus_path=corpus_path, save_dir=str(save_dir),
                      seed=args.seed, eval_groups=eval_groups, refuse_existing=True,
                      extra_meta={"study_id": STUDY_ID, "tag": tag, "config_sha256": config_hash})
    wall = time.time() - started

    import e3_target_manifest as e3m
    import run_manifest
    meta = load_json(save_dir / "train_meta.json")
    write_json({"study_id": STUDY_ID, "stage": "train", "tag": tag, "arm": args.arm,
                "seed": args.seed, "repro": args.repro, "code": state,
                "resolved_config": resolved, "config_sha256": config_hash,
                "checkpoint": e3m.checkpoint_fingerprint(save_dir),
                "train_meta": meta, "wall_clock_s": wall,
                "accelerator": run_manifest.accelerator(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")}, manifest_path)
    print(f"[train] {tag} done in {wall/3600:.2f} h; shuffle {meta.get('shuffle_order_sha256','')[:16]}; "
          f"group losses {meta.get('group_eval_losses')}")


if __name__ == "__main__":
    main()
