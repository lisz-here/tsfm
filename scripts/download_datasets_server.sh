#!/usr/bin/env bash
# ==============================================================================
# TSFM (TimeH2O) 内部服务器公开数据集与 GIFT-Eval 独立下载/分片脚本 (纯 CPU 运行，不占 GPU)
# 所有配置自动读取根目录 `.env`，也可通过命令行环境变量单次覆盖！
#
# 常用用法:
#   1) 后台一键拉齐训练与评测所需全部零泄漏数据 (Chronos-Clean + GiftEvalPretrain + GIFT-Eval):
#      nohup bash scripts/download_datasets_server.sh > download_datasets.log 2>&1 &
#
#   2) 仅补拉或扩容 GiftEvalPretrain (例如从 15GB 增量扩容到 35GB，自动断点续传不重下!):
#      DATASETS_MODE=gifteval_pretrain GIFTEVAL_PRETRAIN_MAX_GB=35 bash scripts/download_datasets_server.sh
#
#   3) 仅下载官方 GIFT-Eval 评测集:
#      DATASETS_MODE=gifteval bash scripts/download_datasets_server.sh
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
DATASETS_MODE="${DATASETS_MODE:-server}"
DATASETS_TIER="${DATASETS_TIER:-core}"
GIFTEVAL_PRETRAIN_MAX_GB="${GIFTEVAL_PRETRAIN_MAX_GB:-15.0}"
DATASETS_MAX_WORKERS="${DATASETS_MAX_WORKERS:-8}"

# 将 HuggingFace 缓存重定向到大容量数据盘 WORK_ROOT 下，彻底防止撑爆服务器 /home 系统盘配额！
export HF_HOME="${HF_HOME:-$WORK_ROOT/.hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

if [ -z "${HF_ENDPOINT:-}" ]; then
    unset HF_ENDPOINT || true
else
    export HF_ENDPOINT
fi

if [ -z "${HF_TOKEN:-}" ]; then
    unset HF_TOKEN || true
else
    export HF_TOKEN
fi

if [ -n "${HTTPS_PROXY:-}" ]; then
    export HTTPS_PROXY
    export HTTP_PROXY="${HTTP_PROXY:-$HTTPS_PROXY}"
fi

mkdir -p "$WORK_ROOT" "$HF_HOME"

echo "=========================================================="
echo " TSFM Server Dataset Downloader (CPU Only)"
echo " WORK_ROOT   : $WORK_ROOT"
echo " HF_HOME     : $HF_HOME"
echo " HF_ENDPOINT : ${HF_ENDPOINT:-https://huggingface.co (official)}"
echo " HF_TOKEN    : $([ -n "${HF_TOKEN:-}" ] && echo 'configured' || echo 'anonymous')"
echo " MODE        : $DATASETS_MODE | GiftEvalPretrain Cap: ${GIFTEVAL_PRETRAIN_MAX_GB} GB | Workers: $DATASETS_MAX_WORKERS"
echo "=========================================================="

python3 -u -m tsfm.datasets_hub.cli \
    --drive-root "$WORK_ROOT" \
    --mode "$DATASETS_MODE" \
    --tier "$DATASETS_TIER" \
    --ge-max-gb "$GIFTEVAL_PRETRAIN_MAX_GB" \
    --max-workers "$DATASETS_MAX_WORKERS"
