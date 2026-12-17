#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_dir="$script_dir/../data_generation"
autoencoder_checkpoint="${AUTOENCODER_CHECKPOINT:-$script_dir/runs/vae/saved_checkpoint/best.pt}"

if [[ ! -f "$data_dir/scenes.npy" ]]; then
  archive="$data_dir/scences.zip"
  if [[ ! -f "$archive" ]]; then
    archive="$data_dir/scenes.zip"
  fi
  unzip -o -j "$archive" '*scenes.npy' -d "$data_dir"
fi

cd "$script_dir"
exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-gpu}" ldm_trainer.py \
  --data_path "$data_dir/scenes.npy" \
  --autoencoder_checkpoint "$autoencoder_checkpoint" \
  --batch_size "${BATCH_SIZE:-16}" \
  --learning_rate 0.0005 \
  --epochs 40 \
  --lr_step_size 10
