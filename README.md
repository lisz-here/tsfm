# TSFM — From-Scratch TimeH2O Synthetic Data & Pretraining Suite

一套同时支持 **普通单卡/多卡 Linux GPU 服务器（实验室主机 / AutoDL / RunPod / 云服务器）** 与 **Google Colab** 的时序基础模型（TimeH2O 架构）从零研发管线，涵盖：

1. **四层合成数据引擎 (`tsfm.synth`)**：GPU 批量 `KernelSynth` 高斯过程 + `Fast TSI` 突变/谐波/脉冲 + 零同步 `TCM` 多变量因果图 + 双通道真实感缺陷滤镜（`clean` + `observed`）。
2. **公开真实数据与防泄漏清洗 (`tsfm.datasets_hub`)**：一键拉取公开预训练集与官方 `Salesforce/GiftEval`，自动剔除重叠数据源生成零泄漏退火分片。
3. **原生翻转等变 TimeH2O 两阶段预训练 (`tsfm.models` & `tsfm.train`)**：奇偶宇称拆分保证严格 $\hat{y}_\tau(-x) = -\hat{y}_{1-\tau}(x)$，支持动态 Patch `{2, 4, 8, 16}`、`RobustRevIN`、单卡及 `torchrun` 多卡 DDP 分布式训练。
4. **官方标准 GIFT-Eval 零样本打榜 (`tsfm.eval`)**：对接 `SalesforceAIResearch/gift-eval` 与 `GluonTS`，输出经 `Seasonal Naive` 归一化的几何平均 `Norm_CRPS` 与 `Norm_MASE`。

---

## 方式一：内部 Linux GPU 服务器（单卡 / 多卡 DDP）

### 1. 环境一键初始化（自动生成根目录 `.env`）
```bash
git clone https://github.com/lisz-here/tsfm.git
cd tsfm
bash scripts/setup_server.sh
```

### 2. 编辑根目录 `.env` 并后台启动
直接在 `.env` 中配置空闲卡号（`CUDA_VISIBLE_DEVICES=0,1`）、数据盘路径（`WORK_ROOT=/data/tsfm`）、HuggingFace 镜像/Token（`HF_ENDPOINT` / `HF_TOKEN`，缓存自动隔离在 `$WORK_ROOT/.hf_cache` 不占 `/home` 系统盘）、模型规模（`TRAIN_PRESET`）与要执行的阶段（`STAGES`）：
```bash
# (可选) 纯 CPU 单独后台先把真实数据集与 GIFT-Eval 下好（不占 GPU，支持断点续传与后续增量扩容）
nohup bash scripts/download_datasets_server.sh > download_datasets.log 2>&1 &

# 一键后台启动全链路训练与打榜
nohup bash scripts/run_server_pipeline.sh > pipeline.log 2>&1 &
tail -f pipeline.log
```

### 3. 分阶段单独调用 CLI（精细调参）
```bash
# (1) 生成合成数据
python -m tsfm.synth.cli --preset auto --sanity-check --out-dir ./workspace/timeh2o_synth_v1

# (2) 下载公开真实数据集 + 官方 GIFT-Eval + 洗出无泄漏退火分片
python -m tsfm.datasets_hub.cli --drive-root ./workspace --mode all --tier core

# (3) 多卡 DDP 训练 102M 旗舰版 (例如 4x RTX 4090 / A100)
torchrun --standalone --nproc_per_node=4 -m tsfm.train.cli \
  --preset base_ddp --phase both --compile \
  --data-root ./workspace/timeh2o_synth_v1 \
  --save-root ./workspace/runs/base_stage1

# (4) Stage-2 公开真实数据退火精调
torchrun --standalone --nproc_per_node=4 -m tsfm.train.cli \
  --preset server_anneal_24g --model-preset base --phase both --compile \
  --data-root ./workspace/timeh2o_synth_v1 \
  --real-univariate-dirs ./workspace/timeh2o_real_pretrain_v1/tsfm_shards_univariate_gifteval_clean \
  --init-ckpt ./workspace/runs/base_stage1/backbone/ckpt_best.pt \
  --warmstart-adapter-ckpt ./workspace/runs/base_stage1/adapter/ckpt_best.pt \
  --save-root ./workspace/runs/base_stage2_real

# (5) 官方 GIFT-Eval 零样本打榜对比
python -m tsfm.eval.gift_eval_cli \
  --gift-eval-dir ./workspace/timeh2o_benchmarks_v1/gift_eval \
  --out-dir ./workspace/eval_results/gift_eval \
  --scope all \
  --models stage1=./workspace/runs/base_stage1/adapter/ckpt_best.pt \
           stage2_real=./workspace/runs/base_stage2_real/adapter/ckpt_best.pt
```

---

## 方式二：Google Colab 启动器（与 Google Drive 联动）

* `sync_data.ipynb`：合成数据集生成落盘
* `download_datasets_colab.ipynb`：纯 CPU 免排队下载公开数据集与 `GIFT-Eval`
* `train_colab.ipynb`：Stage-1 纯合成底座预训练
* `anneal_real_colab.ipynb`：Stage-2 公开真实数据退火精调
* `eval_gifteval_colab.ipynb`：官方 `GIFT-Eval` 零样本评测与对比出图
