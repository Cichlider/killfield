#!/usr/bin/env bash
set -euo pipefail

# Tank Trouble Gen 4 (V4-Hydra-SimBa) Cloud Pipeline for 64C Threadripper + RTX 4090
# Usage:
#   ./train/run_g4_cloud_pipeline.sh bench
#   ./train/run_g4_cloud_pipeline.sh phase1_pilot
#   ./train/run_g4_cloud_pipeline.sh phase2_scale
#   ./train/run_g4_cloud_pipeline.sh phase3_qat

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/venv/main/bin/python}"
TEACHER="${TEACHER:-milestones/v35_wide_512.pt}"
RUN_DIR="${RUN_DIR:-runs/g4_hydra_512}"
THREADS="${THREADS:-96}"
NUM_ENVS="${NUM_ENVS:-4096}"
MBS="${MBS:-65536}"
PPG_MBS="${PPG_MBS:-32768}"
CMD="${1:-help}"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
unset TORCH_LOGS || true

case "$CMD" in
  build)
    ./cpp/build_g4_linux.sh
    ;;

  bench)
    echo "=== [Gen 4 Gate G0] C++ Unit & Throughput Benchmark ==="
    ./build/g4_m0_tests
    echo "=== [Gen 4 Gate G0] PyTorch <-> C++ Parity ==="
    "$PY" train/parity_check_v4.py --states 2048 --threads 8
    echo "=== [Gen 4 Gate G0] 60-Core VecEnvV4 + RTX 4090 Compile Throughput Smoke (8 updates) ==="
    rm -rf /tmp/g4_bench_smoke
    "$PY" train/train_v4_ppg.py \
      --out-dir /tmp/g4_bench_smoke \
      --kickstart-v3-pt "$TEACHER" \
      --num-envs "$NUM_ENVS" --num-threads "$THREADS" --torch-threads 4 \
      --rollout-steps 128 --obsnorm-frames 200000 \
      --max-updates 10 --ppg-every 0 --no-eval --save-every 999 \
      --bf16 --compile --log-every 2
    rm -rf /tmp/g4_bench_smoke
    ;;

  phase1_pilot)
    echo "=== [Gen 4 Phase 1->2] Flagship Full Run (0 -> 2.0B jf, SCReLU, On-Policy Mirror + muP LR) ==="
    mkdir -p "$RUN_DIR"
    "$PY" train/train_v4_ppg.py \
      --out-dir "$RUN_DIR" \
      --kickstart-v3-pt "$TEACHER" \
      --hidden-dim 512 --stem-blocks 2 --policy-blocks 2 --value-blocks 2 --act-kind 0 \
      --num-envs "$NUM_ENVS" --num-threads "$THREADS" --torch-threads 4 \
      --rollout-steps 128 --total-joint-frames 2000000000 \
      --obsnorm-frames 1000000 \
      --k0-lr 2.5e-4 --lr 7.5e-5 --lr-end 8e-6 --lr-ramp-updates 12 --ppg-lr 7.5e-5 \
      --minibatch-size "$MBS" --ppo-epochs 3 --target-kl 0.015 \
      --kickstart-k0-jf 20000000 --kickstart-end-jf 120000000 --kickstart-val-end-jf 80000000 \
      --kick-pol-coef 0.25 --kick-val-coef 0.20 --teacher-temp 1.15 --logit-l2 1e-4 \
      --ema-on-jf 50000000 \
      --mirror-coef 0.05 --caps-coef 0.004 \
      --ppg-every 16 --ppg-epochs1 6 --ppg-epochs2 2 --ppg-beta-clone 1.5 \
      --ppg-minibatch-size "$PPG_MBS" --ppg-env-frac 0.125 --ppg-storage pinned \
      --pfsp-frac 0.30 --main-expl-frac 0.10 --agg-expl-frac 0.10 \
      --scripted-frac 0.03 --div-ema-frac 0.02 --div-tau 1.5 \
      --snapshot-every 30 --expl-min-age 40 --expl-max-age 90 \
      --close-snap-prob 0.20 --close-synth-prob 0.15 --cap750-prob 0.75 --contempt-c 0.0 \
      --bf16 --compile \
      --log-every 10 --eval-every 80 --eval-games 200 --save-every 50 \
      --milestone-every-jf 250000000 --keep-milestones 3 \
      2>&1 | tee -a "$RUN_DIR/train.log"
    ;;

  phase2_scale)
    echo "=== [Gen 4 Phase 2] Flagship Scale-Up (Resume -> 2.0B jf, SCReLU, On-Policy Mirror + muP LR) ==="
    mkdir -p "$RUN_DIR"
    "$PY" train/train_v4_ppg.py \
      --out-dir "$RUN_DIR" \
      --resume "$RUN_DIR/latest.pt" \
      --kickstart-v3-pt "$TEACHER" \
      --hidden-dim 512 --stem-blocks 2 --policy-blocks 2 --value-blocks 2 --act-kind 0 \
      --num-envs "$NUM_ENVS" --num-threads "$THREADS" --torch-threads 4 \
      --rollout-steps 128 --total-joint-frames 2000000000 \
      --k0-lr 2.5e-4 --lr 7.5e-5 --lr-end 8e-6 --lr-ramp-updates 10 --ppg-lr 7.5e-5 \
      --minibatch-size "$MBS" --ppo-epochs 3 --target-kl 0.015 \
      --kickstart-k0-jf 20000000 --kickstart-end-jf 120000000 --kickstart-val-end-jf 80000000 \
      --kick-pol-coef 0.25 --kick-val-coef 0.20 --teacher-temp 1.15 --logit-l2 1e-4 \
      --ema-on-jf 50000000 \
      --mirror-coef 0.05 --caps-coef 0.004 \
      --ppg-every 16 --ppg-epochs1 6 --ppg-epochs2 2 --ppg-beta-clone 1.5 \
      --ppg-minibatch-size "$PPG_MBS" --ppg-env-frac 0.125 --ppg-storage pinned \
      --pfsp-frac 0.30 --main-expl-frac 0.10 --agg-expl-frac 0.10 \
      --scripted-frac 0.03 --div-ema-frac 0.02 --div-tau 1.5 \
      --snapshot-every 30 --expl-min-age 40 --expl-max-age 90 \
      --close-snap-prob 0.20 --close-synth-prob 0.15 --cap750-prob 0.75 --contempt-c 0.0 \
      --bf16 --compile \
      --log-every 10 --eval-every 100 --eval-games 200 --save-every 50 \
      --milestone-every-jf 250000000 --keep-milestones 3 \
      2>&1 | tee -a "$RUN_DIR/train.log"
    ;;

  phase3_qat)
    echo "=== [Gen 4 Phase 3] Final 200M QAT-INT8 Fine-Tune (2.0B -> 2.2B jf) ==="
    QAT_DIR="${QAT_DIR:-runs/g4_hydra_512_qat}"
    mkdir -p "$QAT_DIR"
    "$PY" train/train_v4_ppg.py \
      --out-dir "$QAT_DIR" \
      --resume "$RUN_DIR/latest.pt" --reset-opt --qat \
      --kickstart-v3-pt "$TEACHER" \
      --hidden-dim 512 --stem-blocks 2 --policy-blocks 2 --value-blocks 2 --act-kind 0 \
      --num-envs "$NUM_ENVS" --num-threads "$THREADS" --torch-threads 4 \
      --rollout-steps 128 --total-joint-frames 2200000000 \
      --lr 2.5e-5 --lr-end 4e-6 --lr-ramp-updates 10 --ppg-lr 2.5e-5 \
      --minibatch-size "$MBS" --ppo-epochs 3 --target-kl 0.012 \
      --logit-l2 1e-4 --mirror-coef 0.05 --caps-coef 0.004 \
      --ppg-every 16 --ppg-epochs1 4 --ppg-epochs2 2 --ppg-beta-clone 2.0 \
      --ppg-minibatch-size "$PPG_MBS" --ppg-env-frac 0.125 --ppg-storage pinned \
      --pfsp-frac 0.30 --main-expl-frac 0.10 --agg-expl-frac 0.10 \
      --scripted-frac 0.03 --div-ema-frac 0.02 --div-tau 1.5 \
      --snapshot-every 30 --expl-min-age 40 --expl-max-age 90 \
      --close-snap-prob 0.20 --close-synth-prob 0.15 --cap750-prob 0.75 --contempt-c 0.0 \
      --bf16 \
      --log-every 10 --eval-every 100 --eval-games 200 --save-every 50 \
      --milestone-every-jf 50000000 --keep-milestones 4 \
      2>&1 | tee -a "$QAT_DIR/train.log"
    ;;

  *)
    echo "Usage: $0 {build|bench|phase1_pilot|phase2_scale|phase3_qat}"
    exit 1
    ;;
esac
