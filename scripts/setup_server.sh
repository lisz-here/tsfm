#!/usr/bin/env bash
# ==============================================================================
# TSFM (TimeH2O) 普通 Linux GPU 服务器环境一键初始化脚本
# 适用环境: 实验室多卡服务器 / AutoDL / RunPod / AWS / GCP (Ubuntu / Debian)
# 用法: bash scripts/setup_server.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/4] 检查 Python 与 PyTorch CUDA 环境 ==="
python3 -c "
import torch
print(f'Python OK | PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPUs: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {p.name} ({p.total_memory / 1024**3:.1f} GB)')
" || {
    echo "[提示] 当前环境尚未安装 PyTorch，正在安装标准 PyTorch..."
    pip install -U torch numpy matplotlib
}

echo "=== [2/4] 安装数据集与评测轻量依赖 (不覆盖现有 PyTorch) ==="
pip install -q "safetensors>=0.4" "datasets>=2.18" "huggingface_hub>=0.22" "gluonts>=0.15" "toolz" "scipy" "pandas" "matplotlib"

echo "=== [3/4] 拉取并挂载官方 Salesforce GIFT-Eval 评测框架 ==="
mkdir -p "$REPO_ROOT/external"
if [ ! -d "$REPO_ROOT/external/gift-eval/.git" ]; then
    git clone --depth 1 https://github.com/SalesforceAIResearch/gift-eval.git "$REPO_ROOT/external/gift-eval"
else
    git -C "$REPO_ROOT/external/gift-eval" pull --ff-only || true
fi
pip install -q --no-deps -e "$REPO_ROOT/external/gift-eval"

echo "=== [4/4] 可编辑模式注册本地 tsfm 包并生成默认 .env ==="
pip install -q --no-deps -e "$REPO_ROOT"
if [ ! -f "$REPO_ROOT/.env" ] && [ -f "$REPO_ROOT/.env.example" ]; then
    cp "$REPO_ROOT/.env.example" "$REPO_ROOT/.env"
    echo "已自动初始化根目录配置文件: $REPO_ROOT/.env"
fi

echo "✅ 服务器环境初始化完成！请按需编辑 .env 后运行: bash scripts/run_server_pipeline.sh"
