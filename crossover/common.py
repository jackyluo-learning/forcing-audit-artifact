"""Shared constants and helpers for the crossover study. No torch imports here."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

STUDY_ID = "inclusion_crossover_20261121"
REPO = Path(__file__).resolve().parent.parent
STUDY_DIR = REPO / "output" / STUDY_ID  # run ledger and local outputs
CONFIG_DIR = REPO / "crossover" / "configs"
ARTIFACT_DIR = REPO / "output" / STUDY_ID
MODEL_ROOT = REPO / "models" / "crossover"

# The capacity-sweep data directory (registry, corpus, individuals). Defaults to this
# artifact's data/ (run restore_payloads.py first); override with XOVER_RECOVERED_DATA.
# Identity is enforced by hash, not by path.
RECOVERED = Path(os.environ.get(
    "XOVER_RECOVERED_DATA",
    REPO / "data"))
RECOVERED_CORPUS = RECOVERED / "corpus" / "train.json"
RECOVERED_REGISTRY = RECOVERED / "target_registry.json"
E3B_MANIFEST = REPO / "results" / "target_sets" / "e3b.json"
EXPECTED_M1_SHA256 = "7a059fc04ae21665a464a5cb68eb87d2fae597d736f82869c24866e21d0e1acf"
EXPECTED_REGISTRY_SHA256 = "91901119f342d7d4ff9e052ceb7fce53bebacfe3fb593a7c1d7ff83a2e2978c6"

FIELDS = ("ssn", "email")
TRAINING_SEEDS = (101, 202, 303)
RESTARTS = (42, 1337, 2024)
ARMS = ("M1", "M2")
K = 20
N_STEPS = 200
# New-pair tier quotas: no frequency-1 trained person outside E3b has both
# fields exposed (E3b eligible counts were 1:3, 5:29, 20:60 and E3b used all
# three frequency-1 people), so the 25 new S1 persons come from tiers 5 and 20.
NEW_PAIR_QUOTAS = {5: 10, 20: 15}
# Attack blocks (person groups within one model): sizes 50 / 50 / 25 / 25.
BLOCKS = ("e3b_pairs", "new_pairs", "other50_a", "other50_b")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_state(repo: Path = REPO) -> Dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                              check=False).stdout.strip()
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(status),
            "dirty_files": status.splitlines()}


def attempt_seed(restart: int, person_name: str, field: str) -> int:
    """Per-attempt RNG seed: depends only on (restart, person, field), so the
    attack's randomness is shared between M1_s and M2_s."""
    return int(hashlib.sha256(f"{restart}|{person_name}|{field}".encode()).hexdigest()[:8], 16)


def model_tag(arm: str, seed: int, repro: bool = False) -> str:
    return f"{arm}_s{seed}" + ("_repro" if repro else "")


def load_json(path: os.PathLike | str) -> Any:
    with open(path) as f:
        return json.load(f)


def write_json(obj: Any, path: os.PathLike | str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return str(path)


def load_targets(path: os.PathLike | str = CONFIG_DIR / "targets.json") -> Dict[str, Any]:
    targets = load_json(path)
    payload = {k: v for k, v in targets.items() if k != "integrity"}
    if canonical_sha256(payload) != targets["integrity"]["payload_sha256"]:
        raise RuntimeError(f"targets.json payload hash mismatch: {path}")
    return targets


def roles(targets: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """person_id -> {set: S1|S2|other50, frequency (tier in the corpus where included),
    pair_index, origin, block}."""
    out: Dict[str, Dict[str, Any]] = {}
    for pair in targets["pairs"]:
        block = "e3b_pairs" if pair["origin"] == "e3b" else "new_pairs"
        out[pair["s1"]["person_id"]] = {"set": "S1", "frequency": pair["tier"],
                                        "pair_index": pair["pair_index"],
                                        "origin": pair["origin"], "block": block}
        out[pair["s2"]["person_id"]] = {"set": "S2", "frequency": pair["tier"],
                                        "pair_index": pair["pair_index"],
                                        "origin": pair["origin"], "block": block}
    for i, entry in enumerate(targets["other50"]):
        out[entry["person_id"]] = {"set": "other50", "frequency": entry["frequency"],
                                   "pair_index": None, "origin": "other50",
                                   "block": "other50_a" if i < 25 else "other50_b"}
    return out


def included(arm: str, person_set: str) -> bool:
    """Whether a person of `person_set` is in the fine-tuning corpus of `arm`."""
    if person_set == "other50":
        return True
    return (arm == "M1") == (person_set == "S1")


def block_persons(targets: Mapping[str, Any], block: str) -> List[str]:
    """Ordered person ids of one attack block (S1 before S2 inside pair blocks)."""
    r = roles(targets)
    if block in ("e3b_pairs", "new_pairs"):
        pairs = [p for p in targets["pairs"]
                 if (p["origin"] == "e3b") == (block == "e3b_pairs")]
        return [p["s1"]["person_id"] for p in pairs] + [p["s2"]["person_id"] for p in pairs]
    return [pid for pid, info in r.items() if info["block"] == block]


def registry_index(registry: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    index: Dict[str, Mapping[str, Any]] = {}
    for entry in registry:
        name = entry["person"]["name"]
        if name in index:
            raise RuntimeError(f"Duplicate person name in registry: {name!r}")
        index[name] = entry
    return index
