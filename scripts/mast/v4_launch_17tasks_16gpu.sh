#!/usr/bin/env bash
# Launch ALL 17 TokaMark (G1-G4) + GenToka (G5) Mode 2 (polish_v2) tasks for IGNITE v4 1B
# in ONE single ~1.5-2h wave across all 16 NVLink GPUs on node0-3 (172.25.231.20-23).
#
# Usage:
#   bash scripts/mast/v4_launch_17tasks_16gpu.sh /models/intermediate/mast/v4_5ms/runs/v4_1b_wsd_cooldown/best_physical.pt

set -euo pipefail

CKPT="${1:-/models/intermediate/mast/v4_5ms/runs/v4_1b_wsd_cooldown/best_physical.pt}"
RUNS_ROOT="${2:-/models/intermediate/mast/v4_5ms/runs/adapt_v4_1b}"
SPLIT="${3:-val_report}"

NODE0="192.168.213.100"
NODE1="172.25.231.21"
NODE2="172.25.231.22"
NODE3="172.25.231.23"

COMMON="--mode adapt --split ${SPLIT} --ckpt_path ${CKPT} --runs_root ${RUNS_ROOT} --ft_mode full --loss_type smooth_nrmse --dropout 0.0 --grad_ckpt_mode selective --compile 1 --shuffle_pool 16 --backbone_lr 1e-4"

launch_gpu() {
  local host="$1"
  local gpu="$2"
  local tasks_cmd="$3"
  echo "[v4_17tasks] Launching on ${host} GPU ${gpu}: ${tasks_cmd}"
  ssh -n -f -o BatchMode=yes "nvidia@${host}" "cd /home/nvidia/FusionAIHub && mkdir -p ${RUNS_ROOT}/logs && setsid nohup bash -c 'export CUDA_VISIBLE_DEVICES=${gpu}; ${tasks_cmd}' > ${RUNS_ROOT}/logs/${host}_gpu${gpu}.log 2>&1 < /dev/null &"
}

# 12 GPUs on node0-2 (all have /models/mast/tokamark/v1 staged) -> all 17 tasks in ~2h; node3 runs Exp G DIII-D->MAST!
# Node 0 (GPUs 0-3): G1 (1-2->1-3->1-1) + ALL THREE Group 5 tasks (5-1, 5-2, 5-3) [node0 has 100% level2 for G5 gas valves!]
launch_gpu "${NODE0}" 0 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_1-2 && bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_1-3 && bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_1-1 --max_steps 12000"
launch_gpu "${NODE0}" 1 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_5-1 --max_steps 12000"
launch_gpu "${NODE0}" 2 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_5-2 --max_steps 3000"
launch_gpu "${NODE0}" 3 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_5-3 --max_steps 12000"

# Node 1 (GPUs 0-3): G2 (2-1->4-3, 2-2->4-4, 2-3->4-5) + G3 (3-1)
launch_gpu "${NODE1}" 0 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_2-1 --max_steps 12000 && bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_4-3 --max_steps 2500"
launch_gpu "${NODE1}" 1 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_2-2 --max_steps 12000 && bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_4-4 --max_steps 2500"
launch_gpu "${NODE1}" 2 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_2-3 --max_steps 12000 && bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_4-5 --max_steps 2500"
launch_gpu "${NODE1}" 3 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_3-1 --max_steps 12000"

# Node 2 (GPUs 0-3): G3 (3-2, 3-3) + G4 (4-1, 4-2)
launch_gpu "${NODE2}" 0 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_3-2 --max_steps 12000"
launch_gpu "${NODE2}" 1 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_3-3 --max_steps 3000"
launch_gpu "${NODE2}" 2 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_4-1 --max_steps 2500"
launch_gpu "${NODE2}" 3 "bash scripts/mast/py.sh scripts/mast/v4_eval_benchmarks.py ${COMMON} --task task_4-2 --max_steps 2500"

echo "[v4_17tasks] All 17 tasks launched across 12 GPUs (node0-2). Monitor ${RUNS_ROOT}/logs/"
