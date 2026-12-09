# 两步 matched training：一个固定候选

用户已明确选择验证新假设：从原始 shared_init 训练两步模型。此前提前退出未通过保准确率筛选；这次训练是独立的新实验，不把负结果解释为后两步冗余，也不替换 B1。

## 固定实验

只将 B1 公共配置的 `latent_steps` 从 4 改为 2。沿用 seed 11、2,000 道训练题、完全相同的样本顺序、3 epochs / 750 updates、micro batch 1、累积 8、LR 3e-4、warmup 38、AdamW 单组以及四项损失系数。直接复用 B1 的 update、optimizer、scheduler、验证及保存函数。FP32 主参数 + BF16 autocast。严格加载原始 shared_init，不从已训练 B1 继续。

原始 forward 使用 K+1 个解释监督槽：5 槽变为 3 槽。超过 3 条的参考方程按原规则合并到最后一槽，不丢弃方程，损失仍按有效槽平均。这是减步配置的固有变化，需要如实报告；不能宣称此实验隔离了答案位置适应这一单独机制。

真实 tokenizer 的逐题审计确认：训练集 395/2,000 题、验证集 29/200 题发生参考方程合并；提取出的方程内容均保留。训练集中 1 题没有可提取的方程，沿用原代码规则，不额外删题或改数据。

每 250 updates 记录验证准确率，和 B1 一致；不根据中间验证分数调整配置或提前停止。仅最终 750-update checkpoint 进入比较。不读取测试集。

## 运行

上传 latent_two_upload.tar.gz 和对应 .sha256 到原服务器 /home/user/experiment。使用原 B1 环境：torch 2.7.1、transformers 4.52.4、peft 0.15.2。保留原项目依赖、e3_runs/shared_init.pt、baseline_tuning_runs/b1/last.pt、latent_exit_runs/validation200。

```bash
cd /home/user/experiment
sha256sum -c latent_two_upload.tar.gz.sha256
test ! -e latent_two && tar -xzf latent_two_upload.tar.gz
mkdir -p logs
set -o pipefail
bash latent_two/run_training.sh 2>&1 | tee "logs/latent_two_$(date +%Y%m%d_%H%M%S).log"
```

脚本先做源代码、数据、权重哈希检查和真实小模型行为测试；任一失败即停止。之后执行正式训练的前 2 次更新，保存，再从这个检查点恢复到 750 次更新。前 2 次不会重跑，不是额外试训或新候选。每 50 次更新保存 last.pt。保持同一张 GPU 空闲供本实验使用；最终延迟评估时避免并行 GPU 任务。

断线后先检查原进程是否仍运行，不要重复启动。进程已停止且 last.pt 存在、训练未完成时：

```bash
cd /home/user/experiment
export CUDA_VISIBLE_DEVICES=0
python latent_two/train.py --resume
python latent_two/evaluate.py
python latent_two/export_results.py
```

如果训练已显示 COMPLETE，直接从 evaluate 开始。评估失败会保留现场；重跑可指定新的 `--output`，不要覆盖旧结果，导出默认读取 validation200。不存在保存检查点时保留失败目录，指定新的 `train.py --output` 重启，不能使用 --resume。

## 评估与判断

同一 GPU 会话交错评估：b1_4（原 B1 四步）、b1_2（原 B1 两步提前退出）、two_2（新两步训练）。同一 validation200；BF16 权重 + autocast，greedy，batch=1，64-token 上限。每题每组计时 3 次；每题取中位数，再计算均值，配对 speedup 为逐题比值的中位数。B1 两组必须逐题复现此前提前退出实验的 token 和正确性。延迟包含 prefill、latent、答案生成，排除加载、分词和文本解码；保留答案长度、原始耗时、保留/丢失/新增题目 ID。

两步 latent 预算减少 50%，不等于总推理耗时减少 50%。如果新模型只从 6/200 提高到 8/200，仅表示超过直接提前退出，仍低于 B1 的 12/200。即使达到 12/200，也只是当前验证集总分持平，不能据此作统计等价/非劣效结论。报告样本交换、低基线、单 seed、验证集重复使用限制。没有自动通过阈值、自动换基线或扩大训练。

## 文件

- `latent_two_runs/two/`：训练 contract、逐步日志、session 记录、优化器边界检查点。
- `latent_two_runs/validation200/`：原始预测、三次计时、逐题对照、summary.json、REPORT.md。
- `latent_two_results.tar.gz`：代码与结果；不含权重。
- `local_checks.json`：本地检查范围；模型行为检查由服务器启动脚本强制执行。
- `target_audit.json`：使用真实 tokenizer 和原 get_steps 的逐样本监督分组审计。

服务器上保留 B1、原始 shared_init 和新两步 last.pt。
