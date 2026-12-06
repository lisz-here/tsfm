#!/usr/bin/env bash
# ==============================================================================
# TSFM (TimeH2O) 内部 GPU 服务器全链路训练与 GIFT-Eval 评测脚本
#
# 常用用法:
#   1) 默认使用全部可见 GPU 后台运行全流程:
#      nohup bash scripts/run_server_pipeline.sh > pipeline.log 2>&1 &
#
#   2) 多人共用服务器时，指定空闲显卡 (如 2,3 号卡，自动启用 2 卡 DDP):
#      CUDA_VISIBLE_DEVICES=2,3 nohup bash scripts/run_server_pipeline.sh > pipeline.log 2>&1 &
#
#   3) 仅运行指定阶段 (可选: synth datasets pretrain anneal eval):
#      CUDA_VISIBLE_DEVICES=0 STAGES="pretrain anneal eval" bash scripts/run_server_pipeline.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WORK_ROOT="${WORK_ROOT:-$REPO_ROOT/workspace}"
STAGES="${STAGES:-synth datasets pretrain anneal eval}"
SYNTH_PRESET="${SYNTH_PRESET:-auto}"               # standard | a100 | auto
TRAIN_PRESET="${TRAIN_PRESET:-server_24g}"         # server_24g (29M) | base_ddp (102M)
ANNEAL_PRESET="${ANNEAL_PRESET:-server_anneal_24g}"
EVAL_SCOPE="${EVAL_SCOPE:-short}"                  # quick | short (55) | all (97)
USE_COMPILE="${USE_COMPILE:-1}"

export GIFT_EVAL_REPO="$REPO_ROOT/external/gift-eval"
export PYTHONUNBUFFERED=1

# 优先按 CUDA_VISIBLE_DEVICES 统计分配给当前任务的卡数，避免多人共用服务器误占满全机
if [ -z "${NUM_GPUS:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        IFS=',' read -ra _DEV_ARR <<< "$CUDA_VISIBLE_DEVICES"
        NUM_GPUS="${#_DEV_ARR[@]}"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        NUM_GPUS=$(nvidia-smi -L | wc -l | tr -d ' ')
    else
        NUM_GPUS=0
    fi
fi

if [ "$NUM_GPUS" -gt 1 ]; then
    TRAIN_LAUNCHER="torchrun --standalone --nproc_per_node=$NUM_GPUS -m tsfm.train.cli"
else
    TRAIN_LAUNCHER="python3 -u -m tsfm.train.cli"
fi

COMPILE_FLAG=""
if [ "$USE_COMPILE" = "1" ] && [ "$NUM_GPUS" -ge 1 ]; then
    COMPILE_FLAG="--compile"
fi

SYNTH_DIR="$WORK_ROOT/timeh2o_synth_v1"
REAL_CLEAN_DIR="$WORK_ROOT/timeh2o_real_pretrain_v1/tsfm_shards_univariate_gifteval_clean"
GIFT_EVAL_DIR="$WORK_ROOT/timeh2o_benchmarks_v1/gift_eval"
STAGE1_SAVE="$WORK_ROOT/runs/stage1_${TRAIN_PRESET}"
STAGE2_SAVE="$WORK_ROOT/runs/stage2_${ANNEAL_PRESET}"
EVAL_OUT="$WORK_ROOT/eval_results/gift_eval"

mkdir -p "$WORK_ROOT"
echo "=========================================================="
echo " TSFM Lab Server Pipeline | GPUs=$NUM_GPUS | WORK_ROOT=$WORK_ROOT"
echo " Stages: $STAGES"
echo "=========================================================="

for stage in $STAGES; do
    case "$stage" in
        synth)
            echo ">>> [Stage: synth] 生成四层合成数据集 -> $SYNTH_DIR"
            python3 -u -m tsfm.synth.cli \
                --preset "$SYNTH_PRESET" \
                --sanity-check \
                --out-dir "$SYNTH_DIR"
            ;;
        datasets)
            echo ">>> [Stage: datasets] 下载公开预训练集、GIFT-Eval 并生成无泄漏真实分片 -> $WORK_ROOT"
            python3 -u -m tsfm.datasets_hub.cli \
                --drive-root "$WORK_ROOT" \
                --mode all \
                --tier core
            ;;
        pretrain)
            echo ">>> [Stage: pretrain] Stage-1 纯合成底座预训练 ($TRAIN_PRESET) -> $STAGE1_SAVE"
            $TRAIN_LAUNCHER \
                --preset "$TRAIN_PRESET" \
                --phase both \
                --data-root "$SYNTH_DIR" \
                --save-root "$STAGE1_SAVE" \
                --local-cache none \
                --resume auto \
                --max-minutes 999999 \
                $COMPILE_FLAG
            ;;
        anneal)
            echo ">>> [Stage: anneal] Stage-2 公开真实数据退火精调 ($ANNEAL_PRESET) -> $STAGE2_SAVE"
            WARM_ARG=""
            if [ -f "$STAGE1_SAVE/adapter/ckpt_best.pt" ]; then
                WARM_ARG="--warmstart-adapter-ckpt $STAGE1_SAVE/adapter/ckpt_best.pt"
            fi
            $TRAIN_LAUNCHER \
                --preset "$ANNEAL_PRESET" \
                --phase both \
                --data-root "$SYNTH_DIR" \
                --real-univariate-dirs "$REAL_CLEAN_DIR" \
                --init-ckpt "$STAGE1_SAVE/backbone/ckpt_best.pt" \
                --save-root "$STAGE2_SAVE" \
                --local-cache none \
                --resume auto \
                --max-minutes 999999 \
                $WARM_ARG \
                $COMPILE_FLAG
            ;;
        eval)
            echo ">>> [Stage: eval] 运行官方 GIFT-Eval 零样本打榜 ($EVAL_SCOPE) -> $EVAL_OUT"
            MODELS_LIST=()
            if [ -f "$STAGE1_SAVE/adapter/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage1_synth=$STAGE1_SAVE/adapter/ckpt_best.pt")
            elif [ -f "$STAGE1_SAVE/backbone/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage1_synth=$STAGE1_SAVE/backbone/ckpt_best.pt")
            fi
            if [ -f "$STAGE2_SAVE/adapter/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage2_real_anneal=$STAGE2_SAVE/adapter/ckpt_best.pt")
            elif [ -f "$STAGE2_SAVE/backbone/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage2_real_anneal=$STAGE2_SAVE/backbone/ckpt_best.pt")
            fi
            python3 -u -m tsfm.eval.gift_eval_cli \
                --gift-eval-dir "$GIFT_EVAL_DIR" \
                --out-dir "$EVAL_OUT" \
                --scope "$EVAL_SCOPE" \
                --models "${MODELS_LIST[@]}"
            ;;
        *)
            echo "[Error] 未知阶段: $stage (可选: synth datasets pretrain anneal eval)"
            exit 1
            ;;
    esac
done

echo "✅ 全部阶段执行完毕！权重与评测报告位于: $WORK_ROOT"
