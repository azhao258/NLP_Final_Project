# B1 压缩实验：GitHub 上传交接

## 已整理的范围

本目录包含 B1 四步基线、同一 B1 的三步／两步直接提前退出、从原始共同初始化训练两步模型的相关代码、配置、数据切片、训练日志、逐题输出、原始延迟和核验记录。

两次正式对照的结论均为：**步数减少、推理更快，但观察到的验证准确率从 6% 降到 3%，尚未实现保持准确率的推理压缩。** 三步训练未实施，不要把三步提前退出写成三步重训。

英文入口是 [README.md](README.md)，复现说明是 [REPRODUCE.md](REPRODUCE.md)。本次只整理现有文件，没有启动训练或推理，也没有提交或推送 Git。

## 上传哪些文件

普通 Git 提交整个 `b1_compression/` 目录即可。这个目录不包含 `.pt` 权重、完整原始数据下载、临时运行输出或其他实验的大备份；代码所需的 2,000/200 固定数据切片已经包含。

三份大权重仍保留在原位置，详见 [checkpoints/manifest.json](checkpoints/manifest.json)。提前退出与 B1 共用一份权重。需要公开复现时，再通过 GitHub Release 分片等方式提供权重并补充真实下载地址；不要直接 `git add` 大权重备份目录。

## 在当前仓库中提交

当前工作区有其他未提交修改。先检查暂存区，再仅暂存本目录；不要使用 `git add .`。

```powershell
Set-Location 'D:\NLP_Final_Project'
git status --short
git diff --cached --name-only
python b1_compression/verify_bundle.py --output b1_compression/VERIFICATION.json
git add -- b1_compression
git diff --cached --stat
git diff --cached --name-only
```

确认暂存清单只包含这次要提交的文件后，再执行：

```powershell
git commit -m "Archive B1 latent-step compression experiments"
git branch --show-current
git remote -v
```

根据实际分支推送。若仍在整理时的 `codex/e2-results` 分支且希望先推送该分支：

```powershell
git push -u origin codex/e2-results
```

这不会直接把变更合入 `main`；后续通过 PR 或项目现有流程合并。若分支已变，不要照抄旧分支名。不要为了上传本目录强制推送，也不需要切换或清理其他工作。

如果只通过网页上传，也要保持目录结构，并保留 `.gitattributes` 与 `.gitignore`；这些点文件用于保留原始字节和防止误加大文件。命令行 Git 提交更容易保留完整结构。

## 结果口径

- 两次延迟表使用各自同场 B1 作为对照，不能混算不同场次的耗时。
- 正式独立 BF16 验证分数为 B1 12/200、两步重训 6/200；训练日志中的中间／最终内置验证分数不是主表口径。
- 两步重训从 `shared_init.pt` 开始，不是从训练后的 B1 继续微调。
- 这些减步实验只覆盖验证集；未包含它们的 GSM8K ID、GSM-Hard 或 SVAMP OOD 测试。不能借用其他模型的测试分数。
- B1 的步骤评分已保存；减步组没有同类逐步解释评分导出。
- `source_snapshot/` 内引用 v1、E5 等历史配置是为了保留依赖哈希，不能据此把它们算成本次新增的实验组。

普通代码与结果上传后即可复核统计；在权重公开下载地址补齐前，不应声称读者能仅靠仓库下载完成 GPU 复现。
