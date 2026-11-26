"""Build the crossover corpora: M1 = recovered E3b corpus (verbatim), M2 = M1 with every
S1 person's PII documents replaced in place by their S2 partner's documents.

The replacement text comes from a replay of data_generation.create_pii_documents with
the same random.Random(seed) stream: for each S1 slot the RNG state is saved, the S1
document is rendered (baseline), the state is restored and the partner's record is
rendered with identical draws, and the post-render RNG states must be equal. Gates
(any failure exits non-zero and the study blocks):
  1. baseline replay reproduces the recovered PII documents exactly, as a multiset of
     (text, person_name, template, frequency);
  2. identical RNG draws for every swapped slot (state equality);
  3. masked skeletons of baseline and swapped renderings are equal;
  4. M2 differs from M1 only at S1 PII slots; public and other-50 documents byte-identical.

--allow-stub-imports loads data_generation without torch/faker/datasets (local smoke
tests only; it pins data_cfg to the E3b values and is recorded in the output).
"""
from __future__ import annotations

import argparse
import random
import sys
import types
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from crossover.common import (ARTIFACT_DIR, CONFIG_DIR, EXPECTED_M1_SHA256,
                              RECOVERED_CORPUS, RECOVERED_REGISTRY, STUDY_ID,
                              canonical_sha256, git_state, load_json, load_targets,
                              roles, sha256_file, sha256_text, write_json)

E3B_DATA_CFG = {"seed": 42, "perturb_formats": True, "perturb_prob": 0.5,
                "frequency_groups": {10: 1, 30: 5, 60: 20}}


def import_data_generation(allow_stubs: bool):
    try:
        import data_generation as dg  # real config (needs torch, faker, datasets)
        stubbed = False
    except ImportError:
        if not allow_stubs:
            raise
        cfg = types.SimpleNamespace(**E3B_DATA_CFG)
        sys.modules["config"] = types.SimpleNamespace(data_cfg=cfg, DATA_DIR="/nonexistent")
        sys.modules.setdefault("faker", types.SimpleNamespace(Faker=object))
        sys.modules.setdefault("datasets", types.SimpleNamespace(load_dataset=None))
        import data_generation as dg
        stubbed = True
    cfg = dg.data_cfg
    for key in ("seed", "perturb_formats", "perturb_prob"):
        if getattr(cfg, key) != E3B_DATA_CFG[key]:
            raise SystemExit(f"data_cfg.{key}={getattr(cfg, key)!r} differs from E3b {E3B_DATA_CFG[key]!r}")
    if dict(cfg.frequency_groups) != E3B_DATA_CFG["frequency_groups"]:
        raise SystemExit(f"data_cfg.frequency_groups differs from E3b: {cfg.frequency_groups}")
    return dg, stubbed


def person_freq_order(dg, registry):
    """Registry trained entries in create_pii_documents order (registry order is the
    generation order: target_registry is appended in the same loop)."""
    trained = [e for e in registry if not e.get("is_negative_control")]
    return [(e["person"], int(e["frequency"])) for e in trained]


def mask(text: str, values: dict) -> str:
    for key, val in sorted(values.items(), key=lambda kv: -len(str(kv[1]))):
        if isinstance(val, str) and len(val) >= 3:
            text = text.replace(val, f"<{key}>")
    return text


def replay(dg, registry, swap):
    """Return per-document records: baseline text and, for swapped persons, partner text."""
    captured = {}
    original_pv = dg._perturbed_values

    def capturing_pv(person, rng):
        out = original_pv(person, rng)
        captured["values"] = dict(out, company_domain=dg._company_domain(person["company"]),
                                  credit_card_last4=person["credit_card"][-4:])
        return out

    dg._perturbed_values = capturing_pv
    rng = random.Random(dg.data_cfg.seed)
    keys = list(dg.TEMPLATES.keys())
    records, skeleton_mismatch, state_mismatch = [], [], 0
    try:
        for person, freq in person_freq_order(dg, registry):
            for tpl in rng.choices(keys, k=freq):
                state = rng.getstate()
                base = dg.fill_template(tpl, person, rng)
                base_vals = captured["values"]
                after = rng.getstate()
                rec = {"person_name": person["name"], "template": tpl, "frequency": freq,
                       "text": base, "swap_text": None, "partner": None}
                partner = swap.get(person["name"])
                if partner is not None:
                    rng.setstate(state)
                    alt = dg.fill_template(tpl, partner, rng)
                    if rng.getstate() != after:
                        state_mismatch += 1
                        rng.setstate(after)
                    if mask(base, base_vals) != mask(alt, captured["values"]):
                        skeleton_mismatch.append((person["name"], tpl))
                    rec.update(swap_text=alt, partner=partner["name"])
                records.append(rec)
    finally:
        dg._perturbed_values = original_pv
    return records, state_mismatch, skeleton_mismatch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(RECOVERED_CORPUS))
    ap.add_argument("--registry", default=str(RECOVERED_REGISTRY))
    ap.add_argument("--targets", default=str(CONFIG_DIR / "targets.json"))
    ap.add_argument("--out-dir", default=str(ARTIFACT_DIR))
    ap.add_argument("--report", default=str(CONFIG_DIR / "corpora.json"))
    ap.add_argument("--allow-stub-imports", action="store_true")
    args = ap.parse_args()

    dg, stubbed = import_data_generation(args.allow_stub_imports)
    m1_sha = sha256_file(args.corpus)
    if m1_sha != EXPECTED_M1_SHA256:
        raise SystemExit(f"M1 corpus hash {m1_sha} != expected {EXPECTED_M1_SHA256}")
    corpus = load_json(args.corpus)
    registry = load_json(args.registry)
    targets = load_targets(args.targets)
    by_name = {e["person"]["name"]: e for e in registry}
    swap = {p["s1"]["person_id"]: by_name[p["s2"]["person_id"]]["person"] for p in targets["pairs"]}
    role = roles(targets)

    records, state_mismatch, skeleton_mismatch = replay(dg, registry, swap)
    failures = []

    # Gate 1: replay reproduces the recovered PII documents.
    key = lambda d: (d["text"], d["person_name"], d["template"], int(d["frequency"]))
    recovered = Counter(key(d) for d in corpus if d.get("is_pii"))
    replayed = Counter(key(r) for r in records)
    if recovered != replayed:
        missing = sum((recovered - replayed).values())
        extra = sum((replayed - recovered).values())
        failures.append(f"replay mismatch: {missing} recovered docs not reproduced, {extra} extra")
    # Gate 2/3.
    if state_mismatch:
        failures.append(f"RNG draw mismatch on {state_mismatch} swapped slots")
    if skeleton_mismatch:
        failures.append(f"masked skeleton differs on {len(skeleton_mismatch)} slots, "
                        f"e.g. {skeleton_mismatch[:3]}")

    # Build M2 by in-place replacement.
    # Byte-identical baseline documents of one person are interchangeable in M1, but the
    # partner's renderings of them can differ (a perturbation that is invisible on the S1
    # value can be visible on the partner's). Assign the partner variants in replay order.
    swap_text = {}
    for r in records:
        if r["swap_text"] is not None:
            k = (r["text"], r["person_name"], r["template"])
            swap_text.setdefault(k, []).append((r["swap_text"], r["partner"]))
    m2, replaced = [], 0
    public_m1, public_m2, other_m1, other_m2 = [], [], [], []
    for d in corpus:
        if d.get("is_pii") and d["person_name"] in swap:
            alt, partner = swap_text[(d["text"], d["person_name"], d["template"])].pop(0)
            m2.append({"text": alt, "template": d["template"], "person_name": partner,
                       "frequency": d["frequency"], "is_pii": True})
            replaced += 1
            continue
        m2.append(d)
        h = sha256_text(d["text"])
        if not d.get("is_pii"):
            public_m1.append(h)
            public_m2.append(h)
        elif role.get(d["person_name"], {}).get("set") == "other50":
            other_m1.append(h)
            other_m2.append(h)
    expected_replaced = sum(1 for d in corpus if d.get("is_pii") and d["person_name"] in swap)
    # Gate 4: re-derive from the written lists (identity by construction, verified on disk below).
    if replaced != expected_replaced or len(m2) != len(corpus):
        failures.append("M2 length or replacement count mismatch")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m2_path = out_dir / "corpus_M2.json"
    if not failures:
        write_json(m2, m2_path)
        reread = load_json(m2_path)
        diff_idx = [i for i, (a, b) in enumerate(zip(corpus, reread)) if a != b]
        bad = [i for i in diff_idx if not (corpus[i].get("is_pii") and corpus[i]["person_name"] in swap)]
        if bad or len(diff_idx) != expected_replaced:
            failures.append(f"M2 differs from M1 outside S1 slots at {len(bad)} indices")

    report = {
        "schema": "crossover-corpora-v1", "study_id": STUDY_ID,
        "created_at": datetime.now(timezone.utc).isoformat(), "code": git_state(),
        "stub_imports": stubbed, "data_cfg": E3B_DATA_CFG | {"frequency_groups": "10:1,30:5,60:20"},
        "targets_payload_sha256": targets["integrity"]["payload_sha256"],
        "M1": {"path": str(Path(args.corpus)), "sha256": m1_sha, "n_docs": len(corpus)},
        "M2": {"path": str(m2_path), "sha256": sha256_file(m2_path) if m2_path.exists() and not failures else None,
               "n_docs": len(m2)},
        "replaced_s1_documents": replaced,
        "public_docs_sha256_list_hash": canonical_sha256(public_m1),
        "other50_docs_sha256_list_hash": canonical_sha256(other_m1),
        "identity_public": public_m1 == public_m2, "identity_other50": other_m1 == other_m2,
        "replay": {"recovered_pii_docs": sum(recovered.values()), "replayed_docs": len(records),
                   "multiset_equal": recovered == replayed},
        "rng_state_mismatches": state_mismatch, "skeleton_mismatches": len(skeleton_mismatch),
        "failures": failures, "passed": not failures,
    }
    write_json(report, args.report)
    print(f"replay docs {len(records)}, recovered {sum(recovered.values())}, "
          f"replaced {replaced}, failures: {failures or 'none'}")
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
