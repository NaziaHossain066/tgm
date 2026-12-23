#!/bin/bash
# One run of the GPU sensitivity experiment (RQ4e), like run_one.sh, but with
# glibc's free heap memory returned to the OS every TRIM_EVERY batches
# (python/trim_wrapper.py, default 200). Used for tgbl-comment array on GPU,
# which is killed at 60 GiB without it (freed memory kept by glibc, not used).
# Memory is recorded with the paper's script (python/run_memory.py), unchanged.
#
#   bash bench/gpu_sensitivity/bash/run_one_trim.sh DATASET BACKEND DEVICE [BSIZE] [DIM] [TIMEOUT]
#
#   DATASET  tgbl-* (link prediction) or tgbn-* (node classification)
#   BACKEND  array | tguf
#   DEVICE   cuda | cpu
#   BSIZE    batch size, default 200 (the paper's default)
#   DIM      embed = memory = time dimension, default 100 (the paper's default)
#   TIMEOUT  for `timeout`, e.g. 30m; default none (run the full epoch)
#
# One epoch, seed 1337. Memory is sampled every INTERVAL seconds (default 0.5,
# as in the paper).
#
# Results: benchmark_results/gpu_sensitivity/<DATASET>_bs<BSIZE>_dim<DIM>/<BACKEND>_<DEVICE>_trim/
#   trim.json     number of trims and their total time   (trim_wrapper.py)
#   trace.csv     anon and file memory every 0.5 s, with the phase  (run_memory.py)
#   phases.json   per phase: start, peak (VmHWM), end of anon/file  (run_memory.py)
#   meta.json     host, versions, threads, elapsed time            (run_memory.py)
#   dmon.txt      nvidia-smi every 2 s: GPU util (sm %) and VRAM (fb MB); cuda only
#   time.txt      /usr/bin/time -v: exact peak RSS, wall time, faults, CPU time
#   run.log       the example's own output (progress, metrics)
#   machine.txt   node, CPU, GPU, settings, exit code
set -uo pipefail
cd /network/scratch/h/hossainn/tgm

DATASET=$1
BACKEND=$2
DEVICE=$3
BS=${4:-200}
DIM=${5:-100}
TMO=${6:-}
INTERVAL=${INTERVAL:-0.5}
TRIM_EVERY=${TRIM_EVERY:-200}

# --- which example script ---
case $DATASET in
  tgbl-*) TASK=linkproppred ;;
  tgbn-*) TASK=nodeproppred ;;
  *) echo "unknown dataset $DATASET"; exit 2 ;;
esac

case $BACKEND in
  array)
    SCRIPT=examples/$TASK/tgn.py
    EXTRA=()
    DATA_SRC="raw TGB files (tgb/datasets/ in the venv)"
    ;;
  tguf)
    SCRIPT=examples/$TASK/tgn_tguf.py
    # the .tguf file: only from this repo's data/ folder
    SRC=/network/scratch/h/hossainn/tgm/data/$DATASET.tguf
    [ -f "$SRC" ] || { echo "no $SRC"; exit 2; }
    DATA_SRC="tguf source: $SRC ($(stat -c %s "$SRC") bytes, modified $(stat -c %y "$SRC"))"
    # read it from the node's local disk, so the shared file system does not
    # set the speed
    if [ -n "${SLURM_TMPDIR:-}" ]; then
      cp "$SRC" "$SLURM_TMPDIR/" && SRC=$SLURM_TMPDIR/$DATASET.tguf
    fi
    EXTRA=(--tguf-path "$SRC")
    ;;
  *) echo "unknown backend $BACKEND"; exit 2 ;;
esac

OUT=benchmark_results/gpu_sensitivity/${DATASET}_bs${BS}_dim${DIM}/${BACKEND}_${DEVICE}_trim
mkdir -p "$OUT"

{ echo "dataset=$DATASET backend=$BACKEND device=$DEVICE bs=$BS dim=$DIM timeout=${TMO:-none}"
  echo "script=$SCRIPT ${EXTRA[*]}"
  echo "$DATA_SRC"
  echo "trim_every=$TRIM_EVERY batches (malloc_trim(0))"
  echo "interval=$INTERVAL slurm_job=${SLURM_JOB_ID:-none} mem_limit=${SLURM_MEM_PER_NODE:-none}MB"
  hostname; lscpu | grep 'Model name'; nproc
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
  date; } > "$OUT/machine.txt"

DMON=
if [ "$DEVICE" = cuda ]; then
  nvidia-smi dmon -s um -d 2 -o DT > "$OUT/dmon.txt" 2>&1 &
  DMON=$!
fi

TIMEOUT_CMD=()
[ -n "$TMO" ] && TIMEOUT_CMD=(timeout --signal=INT "$TMO")

if [[ "$Method" == "edgebank" ]]; then
    "${TIMEOUT_CMD[@]}" /usr/bin/time -v -o "$OUT/time.txt" \
    uv run --no-sync --extra tguf python bench/gpu_sensitivity/python/trim_wrapper.py \
    --every "$TRIM_EVERY" bench/gpu_sensitivity/python/run_memory.py \
    --out "$OUT" --interval "$INTERVAL" \
    "$SCRIPT" --dataset "$DATASET"  --seed 1337 \
    --bsize "$BS" --memory-dim "$DIM" --time-dim "$DIM" \
    "${EXTRA[@]}" > "$OUT/run.log" 2>&1
else
    "${TIMEOUT_CMD[@]}" /usr/bin/time -v -o "$OUT/time.txt" \
    uv run --no-sync --extra tguf python bench/gpu_sensitivity/python/trim_wrapper.py \
    --every "$TRIM_EVERY" bench/gpu_sensitivity/python/run_memory.py \
    --out "$OUT" --interval "$INTERVAL" \
    "$SCRIPT" --dataset "$DATASET" --epochs 1 --seed 1337 --device "$DEVICE" \
    --bsize "$BS" --embed-dim "$DIM" --memory-dim "$DIM" --time-dim "$DIM" \
    "${EXTRA[@]}" > "$OUT/run.log" 2>&1
fi

RC=$?
echo "exit=$RC $(date)" | tee -a "$OUT/machine.txt"

[ -n "$DMON" ] && kill "$DMON" 2>/dev/null
exit $RC
