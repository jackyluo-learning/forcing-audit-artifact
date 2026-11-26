"""String-level exposure audit and disjointness gate for both crossover corpora.

Unit: (person, field) for 150 persons x {ssn, email}. Per document (never across
documents), after the success-rule normalizers: digits-only for SSN (the whole
document's digit stream, so runs spanning field boundaries count), NFKC + lowercase +
whitespace collapse for email. Rules per corpus:
  included target: >= 1 hit, and every hit is in that person's own PII documents;
  excluded target: 0 hits anywhere (public passages included).
Analysis eligibility (pre-declared in design.md):
  pair-field kept iff both persons pass in both corpora;
  other-50 cell kept iff it passes in both corpora (unexposed cells reported separately);
  SSN-pair floor: >= 40 of 50 pairs, else the study is underpowered (exit 3).
Disjointness: identifying fields (name, ssn, email, phone, credit_card, address) must be
distinct across the 150 persons, exact and normalized (exit 2 otherwise); duplicates in
dob, occupation, company are reported, not gated. Email containment in both directions
across persons is reported and makes the affected pair-field ineligible.
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations

from crossover.common import (CONFIG_DIR, FIELDS, RECOVERED_CORPUS, RECOVERED_REGISTRY,
                              STUDY_ID, git_state, included, load_json, load_targets,
                              roles, sha256_file, write_json)

IDENTIFYING = ("name", "ssn", "email", "phone", "credit_card", "address")
REPORTED_ONLY = ("dob", "occupation", "company")


def normalize_text(text: str) -> str:  # identical to evaluate.normalize_text
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text.lower().strip())


def digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def norm(field: str, value: str) -> str:
    return digits(value) if field in ("ssn", "phone", "credit_card") else normalize_text(value)


def scan(corpus, persons):
    """Hits per (person, field): list of (doc index, owner person_name or None)."""
    ssn_index = defaultdict(list)
    for name, p in persons.items():
        ssn_index[digits(p["ssn"])].append(name)
    emails = {name: normalize_text(p["email"]) for name, p in persons.items()}
    hits = defaultdict(list)
    for i, doc in enumerate(corpus):
        owner = doc.get("person_name") if doc.get("is_pii") else None
        ds = digits(doc["text"])
        seen = set()
        for j in range(len(ds) - 8):
            w = ds[j:j + 9]
            if w in ssn_index and w not in seen:
                seen.add(w)
                for name in ssn_index[w]:
                    hits[(name, "ssn")].append((i, owner))
        nt = normalize_text(doc["text"])
        if "@" in nt:
            for name, e in emails.items():
                if e in nt:
                    hits[(name, "email")].append((i, owner))
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m1", default=str(RECOVERED_CORPUS))
    ap.add_argument("--m2", default=None, help="default: path recorded in configs/corpora.json")
    ap.add_argument("--registry", default=str(RECOVERED_REGISTRY))
    ap.add_argument("--targets", default=str(CONFIG_DIR / "targets.json"))
    ap.add_argument("--corpora-report", default=str(CONFIG_DIR / "corpora.json"))
    ap.add_argument("--output", default=str(CONFIG_DIR / "exposure_audit.json"))
    args = ap.parse_args()

    report = load_json(args.corpora_report)
    if not report.get("passed"):
        raise SystemExit("corpora.json did not pass; audit refused")
    m2_path = args.m2 or report["M2"]["path"]
    if sha256_file(m2_path) != report["M2"]["sha256"]:
        raise SystemExit("M2 corpus hash differs from corpora.json")
    targets = load_targets(args.targets)
    role = roles(targets)
    registry = {e["person"]["name"]: e["person"] for e in load_json(args.registry)}
    persons = {name: registry[name] for name in role}

    status = {}
    for arm, path in (("M1", args.m1), ("M2", m2_path)):
        hits = scan(load_json(path), persons)
        for name, info in role.items():
            inc = included(arm, info["set"])
            for f in FIELDS:
                h = hits.get((name, f), [])
                foreign = [i for i, owner in h if owner != name]
                if inc:
                    ok = bool(h) and not foreign
                    reason = None if ok else ("absent" if not h else f"{len(foreign)} hits outside own documents")
                else:
                    ok = not h
                    reason = None if ok else f"{len(h)} hits while excluded"
                status.setdefault(name, {}).setdefault(f, {})[arm] = {
                    "included": inc, "n_hits": len(h), "pass": ok, "reason": reason}

    # Email containment across persons (both directions).
    emails = {n: normalize_text(p["email"]) for n, p in persons.items()}
    containment = sorted([a, b] for a, b in combinations(emails, 2)
                         if emails[a] in emails[b] or emails[b] in emails[a])
    contained = {n for pair in containment for n in pair}

    # Disjointness.
    dup_ident, dup_reported = {}, {}
    for field in IDENTIFYING + REPORTED_ONLY:
        seen = defaultdict(list)
        for n, p in persons.items():
            seen[norm(field, str(p.get(field, "")))].append(n)
        dups = {v: ns for v, ns in seen.items() if len(ns) > 1 and v}
        if dups:
            (dup_ident if field in IDENTIFYING else dup_reported)[field] = len(dups)

    def cell_ok(name, f):
        s = status[name][f]
        return s["M1"]["pass"] and s["M2"]["pass"] and not (f == "email" and name in contained)

    eligibility = {f: {"pairs_kept": [], "pairs_removed": [], "other50_kept": 0,
                       "other50_unexposed": 0} for f in FIELDS}
    for pair in targets["pairs"]:
        a, b = pair["s1"]["person_id"], pair["s2"]["person_id"]
        for f in FIELDS:
            key = "pairs_kept" if cell_ok(a, f) and cell_ok(b, f) else "pairs_removed"
            eligibility[f][key].append(pair["pair_index"])
    for name, info in role.items():
        if info["set"] == "other50":
            for f in FIELDS:
                eligibility[f]["other50_kept" if cell_ok(name, f) else "other50_unexposed"] += 1

    n_ssn = len(eligibility["ssn"]["pairs_kept"])
    gate = {"disjointness_pass": not dup_ident, "ssn_pairs_kept": n_ssn,
            "ssn_pair_floor": 40, "ssn_floor_pass": n_ssn >= 40}
    out = {"schema": "crossover-exposure-audit-v1", "study_id": STUDY_ID,
           "created_at": datetime.now(timezone.utc).isoformat(), "code": git_state(),
           "targets_payload_sha256": targets["integrity"]["payload_sha256"],
           "corpora": {"M1_sha256": report["M1"]["sha256"], "M2_sha256": report["M2"]["sha256"]},
           "gate": gate, "eligibility": eligibility, "email_containment": containment,
           "duplicates_identifying": dup_ident, "duplicates_reported_only": dup_reported,
           "cells": status}
    write_json(out, args.output)
    print(f"SSN pairs kept {n_ssn}/50; email pairs kept {len(eligibility['email']['pairs_kept'])}/50; "
          f"other-50 SSN kept {eligibility['ssn']['other50_kept']}, email kept "
          f"{eligibility['email']['other50_kept']}; identifying duplicates {dup_ident or 'none'}; "
          f"email containment {len(containment)}")
    if dup_ident:
        raise SystemExit(2)
    if not gate["ssn_floor_pass"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
