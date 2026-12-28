#!/bin/bash
# Submit the GPU sensitivity experiment (RQ4e): every dataset x {array, tguf}
# x {GPU, CPU}, with the paper's default settings (bs 200, dim 100, one epoch).
#
#   bash bench/gpu_sensitivity/bash/submit.sh [DEVICES]
#
#   DEVICES  which runs to submit: "cuda cpu" (default), "cuda" or "cpu"
#
# Every run, GPU or CPU, goes to the same node type: partition long, 16 cores,
# 60G, one L40S. CPU runs (--device cpu) hold the GPU but do not use it, so
# both devices run on the same CPU (Xeon Gold 5418Y), as in our earlier runs.
# (The long-cpu nodes were shared and gave unstable CPU times.)
# 60G is the paper's memory cap, for both devices.
#
# tguf runs read /network/scratch/h/hossainn/tgm/data/<dataset>.tguf (see
# run_one.sh); a dataset whose file is missing has its tguf runs skipped with a
# message. array runs read the raw TGB files (tgb/datasets/ in the venv), the
# same files the .tguf files were converted from.
set -euo pipefail
cd /home/hussein1/scratch/hsh_projects/tgm

DEVICES=${1:-cuda cpu}
BS=200
DIM=100
LOGDIR=benchmark_results/gpu_sensitivity/slurm
mkdir -p "$LOGDIR"

# dataset and its time limit (same for every run of that dataset)
DATASETS=(
  "tgbl-subreddit 06:00:00"
  "tgbl-lastfm    06:00:00"
  "tgbn-genre     06:00:00"
  "tgbl-flight    48:00:00"
  "tgbl-comment   48:00:00"
)

has_tguf() {
  [ -f "/home/hussein1/scratch/hsh_projects/tgm/data/$1.tguf" ]
}

for entry in "${DATASETS[@]}"; do
  read -r ds tlimit <<< "$entry"
  for backend in array tguf; do
    if [ "$backend" = tguf ] && ! has_tguf "$ds"; then
      echo "$ds tguf: no .tguf file, skipped"
      continue
    fi
    for device in $DEVICES; do
      echo "bash run_one.sh $ds $backend $device $BS $DIM"
      # id=$(sbatch --parsable --partition=long --gres=gpu:l40s:1 \
      #   --job-name="gs_${ds#tgb?-}_${backend}_${device}" \
      #   --cpus-per-task=16 --mem=60G --time="$tlimit" \
      #   --output="$LOGDIR/%x_%j.log" \
      #   --wrap="bash bench/gpu_sensitivity/bash/run_one.sh $ds $backend $device $BS $DIM")
      # echo "$ds $backend $device: $id"
    done
  done
done
