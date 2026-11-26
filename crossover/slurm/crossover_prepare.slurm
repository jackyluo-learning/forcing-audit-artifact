#!/usr/bin/env bash
# inclusion_crossover_20261121 harness: freeze targets (GPT-2 features), build and audit corpora.
#SBATCH --job-name=pii-xover-prep
#SBATCH --partition=<cpu-partition>
#SBATCH --account=<your-account>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the clean crossover checkout}"
mkdir -p output/slurm_logs
module load Python/3.11.5-GCCcore-13.2.0
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${XOVER_RECOVERED_DATA:?set to the accepted E3b checkout data/ directory}"
export XOVER_RECOVERED_DATA
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
accept=(); [[ -n "${XOVER_ACCEPT_BALANCE:-}" ]] && accept=(--accept-balance-failure "$XOVER_ACCEPT_BALANCE")
.venv/bin/python -m crossover.build_targets --features gpt2 --selection "${XOVER_SELECTION:-auto}" ${accept[@]+"${accept[@]}"}
.venv/bin/python -m crossover.build_corpora
.venv/bin/python -m crossover.audit_exposure
echo "[xover-prep] DONE"
