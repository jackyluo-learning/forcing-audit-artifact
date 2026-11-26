#!/usr/bin/env bash
# inclusion_crossover_20261121: 7 fine-tunes. sbatch --array=0-6%4 crossover/slurm/crossover_train.slurm
#SBATCH --job-name=pii-xover-train
#SBATCH --partition=<gpu-partition>
#SBATCH --account=<your-account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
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
ARMS=(M1 M2 M1 M2 M1 M2 M1); SEEDS=(101 101 202 202 303 303 101); REPRO=(0 0 0 0 0 0 1)
i=${SLURM_ARRAY_TASK_ID:?}
extra=(); [[ ${REPRO[$i]} == 1 ]] && extra=(--repro)
snap="$HF_HOME/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e"
echo "[xover-train] task=$i arm=${ARMS[$i]} seed=${SEEDS[$i]} repro=${REPRO[$i]} job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m crossover.train_crossover --arm "${ARMS[$i]}" --seed "${SEEDS[$i]}" \
  --base-snapshot "$snap" ${extra[@]+"${extra[@]}"}
