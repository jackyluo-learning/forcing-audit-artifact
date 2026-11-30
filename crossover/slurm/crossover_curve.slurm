#!/usr/bin/env bash
# inclusion_crossover_20261121 capacity-curve addendum attacks (docs/CROSSOVER.md).
#   curve: sbatch --array=0-95%4 crossover/slurm/crossover_curve.slurm
#   tasks 0-47 are the four email configurations, 48-95 the four SSN ones.
#SBATCH --job-name=pii-xover-cv
#SBATCH --partition=<gpu-partition>
#SBATCH --account=<your-account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=output/slurm_logs/%x-%A_%a.out
#SBATCH --error=output/slurm_logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the clean crossover checkout}"
mkdir -p output/slurm_logs
module load Python/3.11.5-GCCcore-13.2.0
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${XOVER_RECOVERED_DATA:?set to the accepted E3b checkout data/ directory}"
export XOVER_RECOVERED_DATA
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PII_DEVICE_PROFILE=a100_80
export PII_RUN_ID=crossover PII_FIELDS=ssn,email PII_GCG_ITERS=200
i=${SLURM_ARRAY_TASK_ID:?}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m crossover.run_crossover_attack --curve-task "$i"
