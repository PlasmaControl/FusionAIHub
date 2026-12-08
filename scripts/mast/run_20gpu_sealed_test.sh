#!/usr/bin/env bash
# Exact 20-GPU (5-node x 4-GPU) sharded official TokaMark sealed test evaluator.
# Usage: run_20gpu_sealed_test.sh <task_name> <ckpt_on_node0> <out_tag> [eval_batch_size]
set -euo pipefail

TASK="$1"
CKPT_NODE0="$2"
OUT_TAG="$3"
EVAL_BS="${4:-160}"

BASE_LOCAL="/models/intermediate/mast/v4_5ms/runs/tokamark_v1_small_wave2_fixed/${OUT_TAG}"
mkdir -p "$BASE_LOCAL"

echo "[20gpu_eval] Staging best.pt from node0 -> node13 + node1..node3..."
rsync -az "172.25.231.20:${CKPT_NODE0}" "${BASE_LOCAL}/best.pt"
for h in node1 node2 node3; do
  ssh -n "$h" "mkdir -p ${BASE_LOCAL}"
  rsync -az "${BASE_LOCAL}/best.pt" "${h}:${BASE_LOCAL}/best.pt" &
done
wait
echo "[20gpu_eval] Staged best.pt across all 5 nodes (20 GPUs)."

NODES=("172.25.231.20" "node1" "node2" "node3" "LOCAL")
for idx in 0 1 2 3 4; do
  H="${NODES[$idx]}"
  PORT=$((29700 + idx))
  SHARD_DIR="${BASE_LOCAL}/sealed_test_20gpu_s${idx}"
  LOG="${BASE_LOCAL}/sealed_test_20gpu_s${idx}.log"
  if [ "$H" = "LOCAL" ]; then
    setsid -f /models/envs/ignite-mast/bin/torchrun --nproc_per_node=4 --master_port="$PORT" --standalone \
      /home/nvidia/FusionAIHub/scripts/mast/v4_tokamark_adapt.py \
      --mode eval --task "$TASK" \
      --adapt_ckpt "${BASE_LOCAL}/best.pt" \
      --out_dir "$SHARD_DIR" \
      --eval_split test --allow_sealed_test --eval_batch_size "$EVAL_BS" --num_workers 12 \
      --shard_idx "$idx" --num_shards 5 \
      > "$LOG" 2>&1 </dev/null
    echo "[20gpu_eval] Launched shard ${idx}/5 on node13 (LOCAL)"
  else
    CKPT_USE="$CKPT_NODE0"
    if [ "$H" != "172.25.231.20" ]; then
      CKPT_USE="${BASE_LOCAL}/best.pt"
    fi
    ssh -n -f "$H" "mkdir -p ${BASE_LOCAL} && nohup /models/envs/ignite-mast/bin/torchrun --nproc_per_node=4 --master_port=${PORT} --standalone /home/nvidia/FusionAIHub/scripts/mast/v4_tokamark_adapt.py --mode eval --task ${TASK} --adapt_ckpt ${CKPT_USE} --out_dir ${SHARD_DIR} --eval_split test --allow_sealed_test --eval_batch_size ${EVAL_BS} --num_workers 12 --shard_idx ${idx} --num_shards 5 > ${LOG} 2>&1 </dev/null &"
    echo "[20gpu_eval] Launched shard ${idx}/5 on ${H}"
  fi
done
