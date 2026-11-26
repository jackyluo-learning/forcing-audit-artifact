#!/usr/bin/env bash
# inclusion_crossover_20261121 exploratory signal addendum (A1/A2 likelihood scores).
#   sbatch crossover/slurm/crossover_likelihood.slurm
#SBATCH --job-name=pii-xover-ll
#SBATCH --partition=<gpu-partition>
#SBATCH --account=<your-account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the clean crossover checkout}"
mkdir -p output/slurm_logs results/addendum
module load Python/3.11.5-GCCcore-13.2.0
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${XOVER_RECOVERED_DATA:?set to the accepted E3b checkout data/ directory}"
export XOVER_RECOVERED_DATA TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m crossover.likelihood_scores --dry-run
.venv/bin/python -m crossover.likelihood_scores
