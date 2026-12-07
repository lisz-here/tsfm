#!/usr/bin/env bash
# ==============================================================================
# TSFM (TimeH2O) 内部 GPU 服务器全链路训练与 GIFT-Eval 评测脚本
# 所有日常参数均可在仓库根目录 `.env` 中配置！
#
# 用法:
#   1) 按 .env 配置直接后台启动:
#      nohup bash scripts/run_server_pipeline.sh > pipeline.log 2>&1 &
#
#   2) 临时单次覆盖某项参数 (命令行环境变量优先级高于 .env):
#      STAGES="eval" EVAL_SCOPE="all" bash scripts/run_server_pipeline.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -f "$REPO_ROOT/.env" ] && [ -f "$REPO_ROOT/.env.example" ]; then
    cp "$REPO_ROOT/.env.example" "$REPO_ROOT/.env"
    echo "[Init] 已从 .env.example 自动生成默认 .env"
fi

# 加载根目录 .env，同时保留命令行临时传入的同名环境变量优先级
if [ -f "$REPO_ROOT/.env" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [ -z "$line" ] && continue
        key="${line%%=*}"
        val="${line#*=}"
        key="${key//[[:space:]]/}"
        val="${val#\"}"; val="${val%\"}"
        val="${val#\'}"; val="${val%\'}"
        if [ -z "${!key+x}" ]; then
            export "$key=$val"
        fi
    done < "$REPO_ROOT/.env"
fi

WORK_ROOT="${WORK_ROOT:-$REPO_ROOT/workspace}"
STAGES="${STAGES:-synth datasets pretrain anneal eval}"
SYNTH_PRESET="${SYNTH_PRESET:-auto}"
DATASETS_TIER="${DATASETS_TIER:-core}"
GIFTEVAL_PRETRAIN_MAX_GB="${GIFTEVAL_PRETRAIN_MAX_GB:-15.0}"
TRAIN_PRESET="${TRAIN_PRESET:-server_24g}"
ANNEAL_PRESET="${ANNEAL_PRESET:-server_anneal_24g}"
BACKBONE_STEPS="${BACKBONE_STEPS:-0}"
ADAPTER_STEPS="${ADAPTER_STEPS:-0}"
NUM_WORKERS="${NUM_WORKERS:--1}"
USE_COMPILE="${USE_COMPILE:-1}"
EVAL_SCOPE="${EVAL_SCOPE:-short}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"

# 若 .env 中 CUDA_VISIBLE_DEVICES 留空，则 unset 以使用全部可见 GPU；若填了卡号则精准导出
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    unset CUDA_VISIBLE_DEVICES || true
else
    export CUDA_VISIBLE_DEVICES
fi

if [ -z "${HF_ENDPOINT:-}" ]; then
    unset HF_ENDPOINT || true
else
    export HF_ENDPOINT
fi

export GIFT_EVAL_REPO="$REPO_ROOT/external/gift-eval"
export PYTHONUNBUFFERED=1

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

EXTRA_TRAIN_ARGS=(--num-workers "$NUM_WORKERS")
if [ "$BACKBONE_STEPS" -gt 0 ]; then
    EXTRA_TRAIN_ARGS+=(--backbone-steps "$BACKBONE_STEPS")
fi
if [ "$ADAPTER_STEPS" -gt 0 ]; then
    EXTRA_TRAIN_ARGS+=(--adapter-steps "$ADAPTER_STEPS")
fi
if [ "$USE_COMPILE" = "1" ] && [ "$NUM_GPUS" -ge 1 ]; then
    EXTRA_TRAIN_ARGS+=(--compile)
fi

SYNTH_DIR="$WORK_ROOT/timeh2o_synth_v1"
REAL_CLEAN_DIR="$WORK_ROOT/timeh2o_real_pretrain_v1/tsfm_shards_univariate_gifteval_clean"
GE_PT_UNI_DIR="$WORK_ROOT/timeh2o_real_pretrain_v1/gifteval_pretrain_univariate"
GE_PT_MV_DIR="$WORK_ROOT/timeh2o_real_pretrain_v1/gifteval_pretrain_multivariate"
GIFT_EVAL_DIR="$WORK_ROOT/timeh2o_benchmarks_v1/gift_eval"
STAGE1_SAVE="$WORK_ROOT/runs/stage1_${TRAIN_PRESET}"
STAGE2_SAVE="$WORK_ROOT/runs/stage2_${ANNEAL_PRESET}"
EVAL_OUT="$WORK_ROOT/eval_results/gift_eval"

mkdir -p "$WORK_ROOT"
echo "=========================================================="
echo " TSFM Lab Server Pipeline (.env loaded)"
echo " GPUs=$NUM_GPUS (${CUDA_VISIBLE_DEVICES:-all}) | WORK_ROOT=$WORK_ROOT"
echo " Preset: train=$TRAIN_PRESET | anneal=$ANNEAL_PRESET | eval=$EVAL_SCOPE"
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
            echo ">>> [Stage: datasets] 下载公开预训练集、精选 GiftEvalPretrain (${GIFTEVAL_PRETRAIN_MAX_GB}GB) 与 GIFT-Eval -> $WORK_ROOT"
            python3 -u -m tsfm.datasets_hub.cli \
                --drive-root "$WORK_ROOT" \
                --mode all \
                --tier "$DATASETS_TIER" \
                --ge-max-gb "$GIFTEVAL_PRETRAIN_MAX_GB"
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
                "${EXTRA_TRAIN_ARGS[@]}"
            ;;
        anneal)
            echo ">>> [Stage: anneal] Stage-2 公开真实数据退火精调 ($ANNEAL_PRESET) -> $STAGE2_SAVE"
            WARM_ARG=()
            if [ -d "$STAGE1_SAVE/adapter/hf_best" ]; then
                WARM_ARG=(--warmstart-adapter-ckpt "$STAGE1_SAVE/adapter/hf_best")
            elif [ -f "$STAGE1_SAVE/adapter/ckpt_best.pt" ]; then
                WARM_ARG=(--warmstart-adapter-ckpt "$STAGE1_SAVE/adapter/ckpt_best.pt")
            fi
            STAGE1_BACKBONE_INIT="$STAGE1_SAVE/backbone/hf_best"
            if [ ! -f "$STAGE1_BACKBONE_INIT/model.safetensors" ]; then
                STAGE1_BACKBONE_INIT="$STAGE1_SAVE/backbone/ckpt_best.pt"
            fi
            REAL_UNI_DIRS=()
            [ -d "$REAL_CLEAN_DIR" ] && REAL_UNI_DIRS+=("$REAL_CLEAN_DIR")
            [ -d "$GE_PT_UNI_DIR" ] && REAL_UNI_DIRS+=("$GE_PT_UNI_DIR")
            REAL_MV_ARG=()
            if [ -d "$GE_PT_MV_DIR" ]; then
                REAL_MV_ARG=(--real-multivariate-dirs "$GE_PT_MV_DIR")
            fi
            $TRAIN_LAUNCHER \
                --preset "$ANNEAL_PRESET" \
                --phase both \
                --data-root "$SYNTH_DIR" \
                --real-univariate-dirs "${REAL_UNI_DIRS[@]}" \
                "${REAL_MV_ARG[@]}" \
                --init-ckpt "$STAGE1_BACKBONE_INIT" \
                --save-root "$STAGE2_SAVE" \
                --local-cache none \
                --resume auto \
                --max-minutes 999999 \
                "${WARM_ARG[@]}" \
                "${EXTRA_TRAIN_ARGS[@]}"
            ;;
        eval)
            echo ">>> [Stage: eval] 运行官方 GIFT-Eval 零样本打榜 ($EVAL_SCOPE) -> $EVAL_OUT"
            MODELS_LIST=()
            if [ -f "$STAGE1_SAVE/hf_model/model.safetensors" ]; then
                MODELS_LIST+=("stage1_${TRAIN_PRESET}=$STAGE1_SAVE/hf_model")
            elif [ -f "$STAGE1_SAVE/adapter/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage1_${TRAIN_PRESET}=$STAGE1_SAVE/adapter/ckpt_best.pt")
            elif [ -f "$STAGE1_SAVE/backbone/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage1_${TRAIN_PRESET}=$STAGE1_SAVE/backbone/ckpt_best.pt")
            fi
            if [ -f "$STAGE2_SAVE/hf_model/model.safetensors" ]; then
                MODELS_LIST+=("stage2_${ANNEAL_PRESET}=$STAGE2_SAVE/hf_model")
            elif [ -f "$STAGE2_SAVE/adapter/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage2_${ANNEAL_PRESET}=$STAGE2_SAVE/adapter/ckpt_best.pt")
            elif [ -f "$STAGE2_SAVE/backbone/ckpt_best.pt" ]; then
                MODELS_LIST+=("stage2_${ANNEAL_PRESET}=$STAGE2_SAVE/backbone/ckpt_best.pt")
            fi
            python3 -u -m tsfm.eval.gift_eval_cli \
                --gift-eval-dir "$GIFT_EVAL_DIR" \
                --out-dir "$EVAL_OUT" \
                --scope "$EVAL_SCOPE" \
                --batch-size "$EVAL_BATCH_SIZE" \
                --models "${MODELS_LIST[@]}"
            ;;
        *)
            echo "[Error] 未知阶段: $stage (可选: synth datasets pretrain anneal eval)"
            exit 1
            ;;
    esac
done

echo "✅ 全部阶段执行完毕！权重与评测报告位于: $WORK_ROOT"
