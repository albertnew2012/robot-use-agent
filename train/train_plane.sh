#!/usr/bin/env bash
# Converts the recordings and fine-tunes GR00T N1.7 on them, on one or two 24 GB cards.
#   train/train_plane.sh [NAME] [STEPS] [GPUS]     checkpoints go to checkpoints/NAME; GPUS = 1 or 2 (default 2)
# Uses the code and the Python of ~/Desktop/Isaac-GR00T as they are, and starts from its LIBERO checkpoint, which
# already knows this arm, these two cameras and this kind of action.
cd "$(dirname "$0")/.."; REPO=$PWD; NAME=${1:-plane_v1}; STEPS=${2:-12000}; GPUS=${3:-2}
GROOT=${GROOT_REPO:-$HOME/Desktop/Isaac-GR00T}; PY=$GROOT/.venv/bin
$PY/python train/plane_to_lerobot.py data/plane/w* --out data/plane_lerobot || exit 1
cd "$GROOT" || exit 1
ARGS=(--base_model_path checkpoints/GR00T-N1.7-LIBERO/libero_10 --dataset_path "$REPO/data/plane_lerobot"
      --embodiment_tag LIBERO_PANDA --num_gpus "$GPUS" --output_dir "$REPO/checkpoints/$NAME" --save_steps 2000
      --save_total_limit 3 --max_steps "$STEPS" --global_batch_size $((8 * GPUS)) --dataloader_num_workers 6
      --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 --save_only_model)
export WANDB_MODE=disabled
if [ "$GPUS" = 1 ]; then
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} exec $PY/python "$REPO/train/finetune_groot_24gb.py" "${ARGS[@]}"
fi
exec $PY/torchrun --nproc_per_node="$GPUS" --master_port=29500 "$REPO/train/finetune_groot_24gb.py" "${ARGS[@]}"
