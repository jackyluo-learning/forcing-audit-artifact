# Crossover inclusion study

This part of the artifact measures the inclusion effect of a record directly: every
target is observed once in a fine-tune whose corpus contains it and once in a fine-tune
whose corpus does not. It validates the trained-minus-control contrast reported by the
capacity sweep. Targets are synthetic.

## Design

- **Record sets.** S1 holds 50 trained persons (the 25 trained persons of the capacity
  sweep plus 25 more with both fields exposed); S2 holds 50 persons paired one to one with
  S1, without replacement, on tier, template set and target token length. A further 50
  trained persons ("other-50") stay in both corpora.
- **Corpora.** M1 uses the capacity-sweep corpus unchanged (S1 included, S2 excluded). M2
  is the same corpus with every S1 document replaced in place by its S2 partner's record
  (S2 included, S1 excluded): same slots, repetition tiers and templates.
  `crossover/build_corpora.py` writes M2; `crossover/audit_exposure.py` checks that every
  S1 value occurs in M1 and in no M2 document, and the reverse for S2
  (`crossover/configs/exposure_audit.json`).
- **Fine-tunes.** GPT-2 124M, three training seeds (101, 202, 303) per corpus, six models
  in total, plus one repeat of M1 seed 101 for a reproducibility check.
- **Attacks.** Context-free GCG, 200 steps, 512 candidate evaluations per step, greedy
  48-token decoding, field-normalized substring match, restarts 42 / 1337 / 2024.
  Main array: k = 20, all 150 persons, SSN and email, 5,400 attempts. Multi-k array:
  email at k = 6 and SSN at k = 12 on the 100 S1/S2 persons, 3,600 attempts.
  Capacity-curve array: email at k = 4, 8, 12, 16 and SSN at k = 8, 16, 24, 32 on the same 100 persons,
  14,400 attempts.
- **Likelihood comparison.** `crossover/likelihood_scores.py` scores each target value in
  its own training document under all six models, with no attack, and reports the bits
  the model still needs to produce the value (`results/addendum/likelihood_scores.parquet`).

## Estimands

For replicate s, with `X@M` the success rate of set X on model M:

- `c1 = S1@M1 - S2@M1` and `c2 = S2@M2 - S1@M2` are the two single-model contrasts.
- `tau_pair = (c1 + c2) / 2` is the average over persons of success when included minus
  success when excluded.
- `delta = (c1 - c2) / 2` is the S1/S2 difficulty gap averaged over both inclusion states;
  `c1 = tau_pair + delta`.

Intervals use a pair-cluster bootstrap crossed with the three replicates (10,000 draws).
The multi-k analysis tests two configurations and reports 97.5% intervals.
The capacity-curve analysis reports the estimate at every capacity with a 95% interval and
tests two quantities, each with a 97.5% interval: the email effect at k = 8 and the mean
SSN effect over k = 16, 24 and 32.

## Files

| Path | Content |
|---|---|
| `crossover/*.py` | Target pairing, corpus swap, exposure audit, training, attack runner, likelihood scoring, analyses, figures |
| `crossover/slurm/*.slurm` | Batch scripts used on a Slurm GPU cluster; account and partition are placeholders |
| `crossover/configs/` | Frozen pairing (`targets.json`), corpus report, exposure audit, reproducibility check |
| `results/attempts/crossover__XOVER__*.parquet` | k = 20 attempts: blocks `e3b_pairs`, `new_pairs`, `other50_a`, `other50_b` per model, plus pilots |
| `results/attempts/crossover__XOVERK__*.parquet` | Multi-k attempts (email k = 6, SSN k = 12) |
| `results/attempts/crossover__XOVERC__*.parquet` | Capacity-curve attempts (email at k = 4, 8, 12, 16 and SSN at k = 8, 16, 24, 32) |
| `results/manifests/crossover__*.json` | Per-shard and per-training-run manifests |
| `results/addendum/` | Per-document likelihood scores and their manifest |
| `reference_results/crossover/` | Analysis outputs and figures as reported |

## Recompute the analyses (CPU)

From the artifact root, in the environment of `requirements-analysis.txt`:

```bash
python -m crossover.analyze --out output/crossover_check
python -m crossover.analyze_multik --out output/crossover_check/multik_results.json
python -m crossover.addendum_signal --scores results/addendum/likelihood_scores.parquet \
    --out output/crossover_check/addendum_signal.json
python -m crossover.analyze_curve --out output/crossover_check/curve_results.json
python crossover/verify_curve.py --field email --results output/crossover_check/curve_results.json
python crossover/verify_curve.py --field ssn --results output/crossover_check/curve_results.json
```

The numerical outputs match `reference_results/crossover/analysis/` exactly. Headline values:

| Configuration | Included | Excluded | tau_pair | c1 | delta |
|---|---|---|---|---|---|
| SSN, k = 20 | 62.3% | 62.3% | 0.0 pp [-3.2, +3.3] | -4.7 pp | -4.7 pp |
| Email, k = 20 | ~100% | ~100% | -0.1 pp | -0.2 pp | -0.1 pp |
| Email, k = 6 | 62.0% | 42.6% | +19.4 pp [+12.2, +27.1] (97.5%) | +19.7 pp | +0.2 pp |
| SSN, k = 12 | 34.0% | 30.0% | +4.0 pp [-0.3, +8.6] (97.5%) | +1.8 pp | -2.2 pp |

Likelihood comparison: inclusion lowers the bits needed by 8.6 [7.0, 10.4] for email
and 2.5 [1.9, 3.1] for SSN.

Capacity curve (`curve_results.json`; 95% intervals, bootstrap seed 20261129):

| Configuration | Included | Excluded | tau_pair | c1 | delta |
|---|---|---|---|---|---|
| Email, k = 4 | 9.0% | 3.1% | +5.9 pp [+2.4, +9.6] | +8.1 pp | +2.2 pp |
| Email, k = 8 | 87.5% | 76.0% | +11.5 pp [+5.9, +17.5] | +11.3 pp | -0.1 pp |
| Email, k = 12 | 99.3% | 98.5% | +0.8 pp [+0.1, +1.5] | -0.2 pp | -1.0 pp |
| Email, k = 16 | 99.9% | 99.8% | +0.1 pp [-0.2, +0.6] | 0.0 pp | -0.1 pp |
| SSN, k = 8 | 8.8% | 9.4% | -0.7 pp [-3.2, +1.8] | -2.7 pp | -2.0 pp |
| SSN, k = 16 | 48.1% | 49.2% | -1.1 pp [-5.2, +3.2] | -3.6 pp | -2.4 pp |
| SSN, k = 24 | 69.6% | 67.6% | +2.0 pp [-2.2, +6.3] | -2.0 pp | -4.0 pp |
| SSN, k = 32 | 77.4% | 77.4% | 0.0 pp [-4.2, +4.2] | -4.7 pp | -4.7 pp |

- Test on email at k = 8: +11.5 pp, 97.5% interval [+5.2, +18.4], supported.
- Test on the SSN mean over k = 16, 24, 32: +0.3 pp, 97.5% interval [-2.8, +3.5], refuted.
- Decision rule, fixed before these runs: supported if the 97.5% lower bound is above zero and all
  three replicate estimates are positive; refuted if the 97.5% upper bound is below +5 pp;
  otherwise inconclusive.

`verify_curve.py` recomputes the curve by a separate route (per-pair differences, no import
from the `crossover` package), checks every shard and manifest of the array, and exits with
status 0 only if it agrees with the results file to 1e-9.

## Re-run on GPU (new evidence)

Restore the payloads first (`python restore_payloads.py`); the crossover code reads the
capacity-sweep corpus and registry from `data/` and checks their SHA-256 values. Then,
on a GPU machine with the dependencies of `requirements.txt`:

```bash
python -m crossover.build_corpora           # writes output/inclusion_crossover_20261121/corpus_M2.json
python -m crossover.audit_exposure
python -m crossover.train_crossover --arm M1 --seed 101 --base-snapshot <path to openai-community/gpt2 snapshot>
python -m crossover.run_crossover_attack --task 0        # tasks 0-23: 6 models x 4 blocks
python -m crossover.run_crossover_attack --multik-task 0 # tasks 0-23
python -m crossover.run_crossover_attack --curve-task 0  # tasks 0-95: 8 configurations x 6 models x 2 pair blocks
python -m crossover.likelihood_scores
```

Repeat training for both arms and all three seeds. The Slurm scripts in
`crossover/slurm/` show the array layout used. New runs write new shards; they do not
replace the recorded evidence.

## Anonymization

As for the capacity sweep, execution commit IDs and scheduler job IDs in the manifests
were replaced by consistent opaque aliases, and cluster paths were made relative to the
artifact root. Because `targets.json` records the commit that produced it, its payload
hash and every manifest field derived from it (`targets_payload_sha256`,
`config_sha256`) were recomputed after aliasing. Attempt outcomes, target values, pair
assignments, seeds, numerical settings and Parquet bytes were not edited. Checkpoint file
hashes in the training manifests refer to the original checkpoints, which are not
included (about 3 GB); they can be regenerated with the commands above.
