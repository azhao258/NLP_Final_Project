# B1 提前结束诊断：仅推理，不训练

固定 B1 last.pt（SHA256 c20e9ca1b997b1d52404e453ab941a2e247d27b1cdd927a1494dad782247548e），在原 validation200 上比较 4/3/2 个 latent 迭代。沿用原答案边界、greedy、batch=1、64-token 上限和 BF16 weights + autocast；不更改训练配置或 checkpoint，不更新参数，不读取测试集样本。

## 运行

将 latent_exit_upload.tar.gz 和对应 .sha256 上传到服务器 /home/user/experiment，使用原 B1 环境（torch 2.7.1、transformers 4.52.4、peft 0.15.2）。服务器应保留 baseline_next、baseline_tuning、e3/e4/e5 等原项目代码与数据，以及 baseline_tuning_runs/b1/last.pt 和 b1_validation。计时期间避免同 GPU 上的其他任务。

```bash
cd /home/user/experiment
sha256sum -c latent_exit_upload.tar.gz.sha256
test ! -e latent_exit && tar -xzf latent_exit_upload.tar.gz
bash latent_exit/run_diagnostic.sh
```

启动器先运行 CPU 单元检查和固定前 6 题 smoke，再运行全 200 题，任何失败立即停止。所有输出要求新目录；失败后保留现场，不覆盖重跑。smoke 完成而完整运行尚未创建目录时，可单独运行：

```bash
python latent_exit/run.py --output latent_exit_runs/validation200
python latent_exit/export_results.py
```

每个题目、每种步数运行 3 次计时；按题号和重复轮次轮换六种排列，每种步数预热 5 次。计时采用原 common.generate 的 CUDA 同步区间，包含 prefill、latent 和答案生成，不含模型加载、分词、文本解码、解释或 NLL。先取每题三次中位数，再汇总；记录所有原始耗时、答案长度与运行顺序。实际耗时差也可能来自答案长度变化，不应解释为纯 latent 内核加速。

四步输出必须逐题完全复现原 B1 token IDs 和正确性（原记录 12/200），否则拒绝产生完整成功结果。正确答案 NLL 复用原诊断函数：给定固定答案前缀后的数值答案 token 和 EOS，逐题比较再求均值；不把它当作自由生成准确率。

## 产物与解释

- latent_exit_runs/validation200/REPORT.md、summary.json：准确率、保留/丢失/新增 ID、NLL 差、延迟、生成长度、解析失败和截断。
- paired.csv：每题每种步数的对照。
- predictions.jsonl：原始 token、文本、三次计时与运行顺序。
- config.json、complete.json、session.json：来源哈希、完整性检查与总运行时间。
- latent_exit_results.tar.gz 及 .sha256：代码和结果，不含权重。

下载后可执行 `python latent_exit/analyze.py --run <结果目录>` 独立校验和重算。

这是探索性的推理消融，不是训练后的压缩模型。相同总正确数可能只是答对了不同题，应同时报告 gained/lost。验证集已反复使用、B1 只有 6% 准确率，不能以“无显著下降”宣称统计等价，也不预设必须成功的阈值。提前结束失败不排除从 shared_init 做匹配短步数训练的可能性。本包不包含训练命令；后续训练另行决定。

本地 CPU 检查：`python -m unittest latent_exit.test_cpu -v`。小模型测试不代表 B1 GPU 结果。

本次本地环境缺少 peft，且临时依赖下载受到网络限制；真实小模型检查尚未在本地通过，启动器会在已有项目依赖的服务器上首先执行它。纯 Python 的来源核对、统计和报告完整性检查可独立运行；见 local_checks.json。尚无 B1 提前结束实验结果。
