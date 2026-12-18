#!/usr/bin/env bash
# Usage: MODEL_PATH=... PACKED=... ./run_repro.sh <stage>
#   data | baseline | random | bcomp | bcomp-xfer
# baseline = 3 runs each of: original setup, and the setup with only the missing convolution kernel filled in.
# LLM_ARGS (bcomp stages), e.g. "--llm claude-cli:opus". The LLM bill or quota is the caller's.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD; PY=$ROOT/venv-gpu/bin/python; OUT=${OUT:-$ROOT/results}; GPUS=${GPUS:-8}; mkdir -p "$OUT"
: "${MODEL_PATH:?set MODEL_PATH}" "${PACKED:?set PACKED}"; export MODEL_PATH PACKED
one() {  # name patch_file
  local d=$OUT/baseline/$1; rm -rf "$d"; mkdir -p "$d"; cp job/*.py job/*.json "$d/"; cp "$2" "$d/train_patches.py"
  (cd "$d" && "$PY" -m torch.distributed.run --nproc_per_node "$GPUS" --master_port 29640 train_hf.py --output_dir out \
    --save_strategy no --max_steps 30 --logging_steps 1 --disable_tqdm true --report_to none --learning_rate 1e-5 \
    --bf16 true --fsdp "full_shard auto_wrap" --fsdp_config fsdp_v2.json --model_path "$MODEL_PATH" --packed "$PACKED" \
    --seq_len 4096 --optim adamw_torch --gradient_checkpointing true --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 --dataloader_num_workers 2 > train.log 2>&1) || { tail -30 "$d/train.log"; exit 1; }
}
search() {  # name strategy experience [llm args]
  local d=$OUT/$1; [ ! -e "$d" ] || { echo "$d exists: move it away first"; exit 1; }
  cp -r job "$d"; rm -f "$d/train_patches_convfix.py"
  # a separate home per arm: otherwise one arm's results become another arm's prior experience
  (cd "$d" && INFRARSI_HOME=$d/home "$ROOT/venv-gpu/bin/infrarsi" run --strategy "$2" --experience "$3" --screens 16 \
    -y --no-interactive "${@:4}")
}
case ${1:?stage} in
  data) "$PY" job/make_data.py --out "$PACKED" --tokenizer "$MODEL_PATH" ;;
  baseline) for i in 1 2 3; do one orig-$i job/train_patches.py; one convfix-$i job/train_patches_convfix.py; done
            "$PY" analysis/summarize_baseline.py "$OUT/baseline" ;;
  random) search random random off --llm none ;;
  bcomp) search bcomp-cold bcomp off ${LLM_ARGS:?set LLM_ARGS} ;;
  bcomp-xfer) search bcomp-xfer bcomp auto ${LLM_ARGS:?set LLM_ARGS} ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
