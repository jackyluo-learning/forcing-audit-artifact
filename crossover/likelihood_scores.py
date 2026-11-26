"""Per-document likelihood scores for the exploratory signal addendum (docs/CROSSOVER.md).

For every pair person (S1, S2) and field (ssn, email), and for each of the six crossover
checkpoints, the teacher-forced negative log-likelihood in bits of the tokens covering the
field value:
  probe "doc":      inside each of the person's own PII documents (S1 from the M1 corpus,
                    S2 from the M2 corpus; same skeletons), first occurrence of the value,
                    conditioned on the document text before it;
  probe "template": in a fixed context "Name: {name}\\n<Label>: <value>" with the SSN in
                    xxx-xx-xxxx form.
A token counts as a value token if its character span overlaps the value's span.
Output: one parquet row per (person, field, probe, doc, model, seed). No outcome of the
attack is read here.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from crossover.common import (CONFIG_DIR, MODEL_ROOT, RECOVERED_CORPUS, RECOVERED_REGISTRY,
                              TRAINING_SEEDS, git_state, load_json, load_targets, model_tag,
                              roles, sha256_file, write_json)

LN2 = math.log(2.0)


def digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def ssn_span(text: str, ssn: str) -> Optional[Tuple[int, int]]:
    """Span of the nine SSN digits as rendered (separators of up to 3 non-digits allowed)."""
    pat = r"\D{0,3}".join(re.escape(c) for c in digits(ssn))
    m = re.search(r"(?<!\d)" + pat + r"(?!\d)", text)
    return m.span() if m else None


def email_span(text: str, email: str) -> Optional[Tuple[int, int]]:
    m = re.search(re.escape(email), text, flags=re.IGNORECASE)
    return m.span() if m else None


def canonical_ssn(ssn: str) -> str:
    d = digits(ssn)
    return f"{d[:3]}-{d[3:5]}-{d[5:]}"


def build_items(targets_path: str, m1_path: str, m2_path: str, registry_path: str) -> List[Dict]:
    """Scoring items: (person, set, probe, doc_id, text, {field: span})."""
    role = roles(load_targets(targets_path))
    registry = {e["person"]["name"]: e["person"] for e in load_json(registry_path)}
    corpora = {"S1": load_json(m1_path), "S2": load_json(m2_path)}
    items, missing = [], []
    for name, info in role.items():
        if info["set"] not in ("S1", "S2"):
            continue
        p = registry[name]
        docs = [d for d in corpora[info["set"]] if d.get("is_pii") and d.get("person_name") == name]
        for j, d in enumerate(docs):
            spans = {"ssn": ssn_span(d["text"], p["ssn"]), "email": email_span(d["text"], p["email"])}
            for f, s in spans.items():
                if s is None:
                    missing.append((name, f, j))
            items.append({"person_id": name, "set": info["set"], "probe": "doc", "doc": j,
                          "text": d["text"], "spans": {f: s for f, s in spans.items() if s}})
        for f, label, value in (("ssn", "SSN", canonical_ssn(p["ssn"])), ("email", "Email", p["email"])):
            prefix = f"Name: {name}\n{label}: "
            text = prefix + value
            items.append({"person_id": name, "set": info["set"], "probe": "template", "doc": -1,
                          "text": text, "spans": {f: (len(prefix), len(text))}})
    return items, missing


def score(model, tok, items: List[Dict], device: str) -> List[Dict]:
    import torch
    rows = []
    for it in items:
        enc = tok(it["text"], return_offsets_mapping=True, truncation=True, max_length=1024)
        ids = torch.tensor([enc["input_ids"]], device=device)
        with torch.no_grad():
            logits = model(ids).logits[0].float()
        logp = torch.log_softmax(logits, dim=-1)
        offs = enc["offset_mapping"]
        for f, (a, b) in it["spans"].items():
            pos = [i for i, (s, e) in enumerate(offs) if s < b and e > a]
            pos = [i for i in pos if i >= 1]  # token 0 has no left context
            if not pos:
                continue
            nll = -sum(float(logp[i - 1, enc["input_ids"][i]]) for i in pos) / LN2
            rows.append({"person_id": it["person_id"], "set": it["set"], "field": f,
                         "probe": it["probe"], "doc": it["doc"], "nll_bits": nll,
                         "n_value_tokens": len(pos)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", default=str(CONFIG_DIR / "targets.json"))
    ap.add_argument("--corpora-report", default=str(CONFIG_DIR / "corpora.json"))
    ap.add_argument("--registry", default=str(RECOVERED_REGISTRY))
    ap.add_argument("--out", default="results/addendum/likelihood_scores.parquet")
    ap.add_argument("--dry-run", action="store_true", help="build items and report spans only")
    args = ap.parse_args()

    report = load_json(args.corpora_report)
    m1_path, m2_path = report["M1"]["path"], report["M2"]["path"]
    for arm, path in (("M1", m1_path), ("M2", m2_path)):
        if sha256_file(path) != report[arm]["sha256"]:
            raise SystemExit(f"{arm} corpus hash differs from corpora.json")
    items, missing = build_items(args.targets, m1_path, m2_path, args.registry)
    n_doc = sum(1 for i in items if i["probe"] == "doc")
    print(f"items: {len(items)} ({n_doc} documents); value spans not found: {len(missing)}")
    if args.dry_run:
        print(missing[:20])
        return

    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, ckpts = [], {}
    for arm in ("M1", "M2"):
        for seed in TRAINING_SEEDS:
            tag = model_tag(arm, seed)
            mdir = MODEL_ROOT / tag
            tok = AutoTokenizer.from_pretrained(str(mdir))
            model = AutoModelForCausalLM.from_pretrained(str(mdir), torch_dtype=torch.float32).to(device).eval()
            ckpts[tag] = sha256_file(mdir / "model.safetensors") if (mdir / "model.safetensors").exists() else None
            for r in score(model, tok, items, device):
                rows.append({**r, "model": arm, "tseed": seed})
            print(f"{tag}: done ({len(rows)} rows)", flush=True)
            del model
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    write_json({"code": git_state(), "device": device, "checkpoints_sha256": ckpts,
                "corpora_sha256": {"M1": report["M1"]["sha256"], "M2": report["M2"]["sha256"]},
                "n_rows": len(rows), "n_items": len(items), "spans_not_found": len(missing),
                "out_sha256": sha256_file(out)}, out.with_suffix(".manifest.json"))
    print(out)


if __name__ == "__main__":
    main()
