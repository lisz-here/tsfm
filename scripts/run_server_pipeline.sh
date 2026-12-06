#!/usr/bin/env bash
# ==============================================================================
# TSFM (TimeH2O) 普通 Linux 服务器全链路无人值守训练与打榜脚本
#
# 特性:
#   - 自动检测单卡 / 多卡 (NUM_GPUS > 1 自动启用 torchrun DDP 分布式加速)
#   - 支持通过环境变量自由组合阶段、指定数据盘目录 (如 AutoDL 的 /root/autodl-tmp)
#   - 支持国内服务器开启 HF 镜像 (USE_HF_MIRROR=1) 与跑完自动关机停费 (AUTO_POWEROFF=1)
#
# 常用启动示例:
#   1) 后台一键跑全流程 (断开 SSH / 关电脑不中断):
#      nohup bash scripts/run_server_pipeline.sh > train_pipeline.log 2>&1 &
#      tail -f train_pipeline.log
#
#   2) 国内 AutoDL (数据放数据盘 + 开 HF 镜像 + 跑完自动关机省钱):
#      WORK_ROOT=/root/autodl-tmp/tsfm_work USE_HF_MIRROR=1 AUTO_POWEROFF=1 \
#      nohup bash scripts/run_server_pipeline.sh > train.log 2>&1 &
#
#   3) 只跑训练+退火+评测 (已有数据):
#      STAGES="pretrain anneal eval" bash scripts/run_server_pipeline.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# ---- 可配置环境变量 ----
WORK_ROOT="${WORK_ROOT:-$REPO_ROOT/workspace}"
STAGES="${STAGES:-synth datasets pretrain anneal eval}"
SYNTH_PRESET="${SYNTH_PRESET:-auto}"               # smoke | standard | a100 | auto
TRAIN_PRESET="${TRAIN_PRESET:-server_24g}"         # tiny_l4 | server_24g (29M) | base_ddp (102M)
ANNEAL_PRESET="${ANNEAL_PRESET:-server_anneal_24g}"
EVAL_SCOPE="${EVAL_SCOPE:-short}"                  # quick | short (55 tasks) | all (97 tasks)
USE_COMPILE="${USE_COMPILE:-1}"                    # 服务器多核 CPU 默认开启 torch.compile 加速
USE_HF_MIRROR="${USE_HF_MIRROR:-0}"                # 国内服务器设为 1 自动走 hf-mirror.com
AUTO_POWEROFF="${AUTO_POWEROFF:-0}"                # 按量计费租卡设为 1，全部完成后自动 shutdown -h now

if [ "$USE_HF_MIRROR" = "1" ]; then
    export HF_ENDPOINT="https://hf-mirror.com"
    echo "[Mirror] HF_ENDPOINT=$HF_ENDPOINT"
fi

export GIFT_EVAL_REPO="$REPO_ROOT/external/gift-eval"
export PYTHONUNBUFFERED=1

# 自动检测可用 GPU 数量
if [ -z "${NUM_GPUS:-}" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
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

SYNTH_DIR="$WORK_ROOT/timeh2o_synth_v1"
REAL_CLEAN_DIR="$WORK_ROOT/timeh2o_real_pretrain_v1/tsfm_shards_univariate_gifteval_clean"
GIFT_EVAL_DIR="$WORK_ROOT/timeh2o_benchmarks_v1/gift_eval"
STAGE1_SAVE="$WORK_ROOT/runs/stage1_${TRAIN_PRESET}"
STAGE2_SAVE="$WORK_ROOT/runs/stage2_${ANNEAL_PRESET}"
EVAL_OUT="$WORK_ROOT/eval_results/gift_eval"

mkdir -p "$WORK_ROOT"
echo "=========================================================="
echo " TSFM Server Pipeline | GPUs=$NUM_GPUS | WORK_ROOT=$WORK_ROOT"
echo " Stages: $STAGES"
echo "=========================================================="

COMPILE_FLAG=""
if [ "$USE_COMPILE" = "1" ] && [ "$NUM_GPUS" -ge 1 ]; then
    COMPILE_FLAG="--compile"
fi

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
                --max-minutes 10000 \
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
                --max-minutes 10000 \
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

echo "✅ 全部指定阶段执行完毕！结果保存在: $WORK_ROOT"

if [ "$AUTO_POWEROFF" = "1" ]; then
    echo "🔌 AUTO_POWEROFF=1 已开启，10 秒后自动执行系统关机以停止计费..."
    sleep 10
    sudo poweroff || shutdown -h now || true
fi
