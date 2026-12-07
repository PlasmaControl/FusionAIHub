#!/usr/bin/env bash
# Wait for all 5 nodes (20 GPUs) shard pickles, merge exact official score.json, and push Slide 10 live.
# Usage: wait_merge_20gpu_sealed_test.sh <task_name> <out_tag> <qa_png_path>
set -euo pipefail

TASK="$1"
OUT_TAG="$2"
QA_PNG="$3"

BASE="/models/intermediate/mast/v4_5ms/runs/tokamark_v1_small_wave2_fixed/${OUT_TAG}"
MERGED="${BASE}/sealed_test_20gpu_merged"
mkdir -p "$MERGED"

NODES=("172.25.231.20" "node1" "node2" "node3" "LOCAL")

echo "[wait_20gpu] Waiting for all 5 shards of ${TASK} (${OUT_TAG})..."
for iter in $(seq 1 240); do
  READY=0
  for idx in 0 1 2 3 4; do
    H="${NODES[$idx]}"
    F="${BASE}/sealed_test_20gpu_s${idx}/eval_test/shard_${idx}_of_5.pkl"
    if [ "$H" = "LOCAL" ]; then
      [ -f "$F" ] && READY=$((READY + 1))
    else
      OK=$(ssh -n "$H" "[ -f $F ] && echo 1 || echo 0" 2>/dev/null || echo 0)
      [ "$OK" = "1" ] && READY=$((READY + 1))
    fi
  done
  if [ "$READY" -eq 5 ]; then
    echo "[wait_20gpu] ALL 5 SHARDS READY at $(date -u +%H:%M:%S)!"
    break
  fi
  sleep 8
done

if [ "$READY" -ne 5 ]; then
  echo "[wait_20gpu] TIMEOUT: only ${READY}/5 shards ready"
  exit 1
fi

SHARDS=()
for idx in 0 1 2 3 4; do
  H="${NODES[$idx]}"
  F="${BASE}/sealed_test_20gpu_s${idx}/eval_test/shard_${idx}_of_5.pkl"
  DST="${MERGED}/shard_${idx}_of_5.pkl"
  if [ "$H" = "LOCAL" ]; then
    cp "$F" "$DST"
  else
    rsync -az "${H}:${F}" "$DST"
  fi
  SHARDS+=("$DST")
done

CUDA_VISIBLE_DEVICES="" /models/envs/ignite-mast/bin/python \
  /home/nvidia/FusionAIHub/scripts/mast/merge_v4_eval_shards.py \
  --shards "${SHARDS[@]}" \
  --out_dir "$MERGED"

mkdir -p "/models/intermediate/mast/v4_5ms/eval/sealed_tokamark_test_v1_small/${TASK}"
cp "${MERGED}/score.json" "/models/intermediate/mast/v4_5ms/eval/sealed_tokamark_test_v1_small/${TASK}/score.json"
cat "/models/intermediate/mast/v4_5ms/eval/sealed_tokamark_test_v1_small/${TASK}/score.json"

CUDA_VISIBLE_DEVICES="" /models/envs/ignite-mast/bin/python \
  /home/nvidia/FusionAIHub/scripts/mast/paper_figures/fig5_tokamark_live_slide.py
gslides mutate replace-image 1J8VW0vyOsihxG4BTq6kFco2knBtumDoU5DxKcBr4w3k \
  --element SLIDES_API932129664_0 \
  --file /models/intermediate/mast/v4_fpp_5ms/eval/presentation_figures/fig5_tokamark_live_slide.png
gslides readonly export-thumbnail 1J8VW0vyOsihxG4BTq6kFco2knBtumDoU5DxKcBr4w3k "$QA_PNG" --slide s5_slide
echo "[wait_20gpu] DONE! Live thumbnail saved to ${QA_PNG}"
