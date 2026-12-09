# B1 latent-step compression experiments

This directory archives three completed experiments: the four-step B1 baseline, inference-only early exit from B1, and matched two-step training from the original shared initialization. It includes frozen source code, the exact training/validation slices, training logs, per-question predictions, raw timings, analysis, and provenance.

**Result:** fewer latent steps reduced measured inference latency, but neither early exit nor two-step retraining preserved B1's observed validation accuracy. These experiments did not achieve accuracy-preserving compression under the tested configuration and budget.

## Results

All results below use the same 200-question GSM8k-Aug **validation** split. Each table is a separate timing session; compare latency only within its table.

**Session A: frozen B1 checkpoint, inference-only early exit**

| Training steps | Inference steps | Correct / 200 | Retained B1 correct / 12 | Latent-step reduction | Mean latency (ms) | Latency reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 12 (6%) | 12 | 0% | 235.48 | 0% |
| 4 | 3 | 6 (3%) | 4 | 25% | 215.71 | 8.40% |
| 4 | 2 | 6 (3%) | 4 | 50% | 193.74 | 17.73% |

**Session B: matched two-step training**

| Arm | Training steps | Inference steps | Correct / 200 | Retained B1 correct / 12 | Mean latency (ms) | Latency reduction |
|---|---:|---:|---:|---:|---:|---:|
| B1 four-step control | 4 | 4 | 12 (6%) | 12 | 241.62 | 0% |
| Same B1, early exit | 4 | 2 | 6 (3%) | 4 | 197.90 | 18.09% |
| Retrained two-step model | 2 | 2 | 6 (3%) | 3 | 197.87 | 18.11% |

The retrained model starts from **the same original `shared_init.pt` used by B1**, not from the trained B1 checkpoint. It retains 3 of B1's 12 correct answers, loses 9, and gains 3. Relative to direct two-step early exit, it shares 2 correct answers, gains 4, and loses 4. Three-step and two-step early exit share only 3 correct answers despite the same total score.

The four-step early-exit control reproduces all 200 B1 output token sequences and correctness labels. No arm has an answer parse failure or length truncation. The separate original B1 evaluation also scores 12/200; its 240.384 ms latency belongs to another session and is not substituted into either table.

`results/summary.csv` contains the six full-precision rows. Its `source` paths are historical paths in the original workspace; equivalent files are at `results/early_exit/validation200/summary.json` and `results/two_step/validation200/summary.json`. Their hashes are unchanged.

## Experimental controls

| Setting | B1 and matched two-step training |
|---|---|
| Data | First 2,000 GSM8k-Aug training rows; 200 separate validation rows |
| Initialization | Identical archived `shared_init.pt`, including RNG state |
| Seed / sample order | Seed 11; identical shuffled order for each epoch |
| Training budget | 3 epochs, 750 optimizer updates, 6,000 sample presentations |
| Batch | Micro batch 1, gradient accumulation 8 |
| Optimizer | AdamW; learning rate 3e-4, weight decay 0.01, warmup 38 |
| LoRA | Rank 128, alpha 32, dropout 0.1 |
| Precision | Training: FP32 master parameters + BF16 autocast; independent evaluation: BF16 weights + autocast |
| Evaluation | Greedy generation, batch size 1, maximum 64 answer tokens |

Only `latent_steps` differs between the saved B1 and two-step training configurations. Reducing K also changes the original model's explanation supervision from K+1=5 slots to 3 slots. Excess reference equations are merged into the final slot for 395/2,000 training and 29/200 validation examples. This is an intrinsic consequence of the configuration, so the experiment does not isolate a single internal mechanism.

Latency is the **mean of per-question medians over three interleaved repeats** on an NVIDIA RTX A6000. It includes prefill, latent steps and answer generation, and excludes loading, tokenization and text decoding. The CSV's median paired speedup is a different statistic from the percentage reduction in mean latency. A 50% reduction in latent steps is not a 50% reduction in total latency or total model computation.

Final checkpoint selection is fixed at update 750. The training logs' in-loop final scores (B1 9/200; two-step 8/200) use a different numerical execution path from the independent BF16 evaluations. Use **12/200 and 6/200** for the tables above; do not select an intermediate checkpoint by its validation score.

## Directory guide

| Path | Contents |
|---|---|
| `source_snapshot/` | Historical code/configuration in the original relative layout; 51 locked source paths restored exactly |
| `data/` | Exact 2,000 train and 200 validation examples, with split manifest |
| `results/b1/training/` | B1 final-run log, configuration, contract, optimizer groups, initialization and sample order |
| `results/b1/validation/` | B1 summary, 200 answer predictions and 200 decoded explanations |
| `results/b1/step_analysis/` | B1-only extracted step scores and summary: strict 1/478, compatible 2/478, arithmetic validity 1,000/1,000 |
| `results/b1/pilot60/`, `results/b1/probe32/` | Supplementary pilot and 32-question probes; separate from the 200-question result |
| `results/early_exit/validation200/` | Four-/three-/two-step outputs, three raw timings per question and arm, paired changes and report |
| `results/early_exit/smoke/` | Preliminary smoke check, separate from the formal result |
| `results/two_step/training/` | Two-step final-run log and complete training metadata |
| `results/two_step/validation200/` | Three-arm outputs, raw timings, paired changes and report |
| `provenance/` | Original local audits, download records and B1-only extraction provenance |
| `checkpoints/manifest.json` | Three large external checkpoint identities and restoration paths |
| `MANIFEST.json`, `VERIFICATION.json` | File hashes and the latest portable CPU audit |

The source snapshot includes shared dependencies from `e1`–`e5`, `baseline_next` and CODI, and frozen metadata referring to previous experiments. They are dependencies, not additional result arms. Historical source README files describe the plans at the time they were written; the completed result tables above and archived outputs take precedence for experiment status. The upstream SIM-CoT license is preserved at `source_snapshot/SIM-CoT/LICENSE`.

## Verification and reproduction

No GPU or model weights are needed to verify the archive and recompute the main statistics:

```bash
python b1_compression/verify_bundle.py --output b1_compression/VERIFICATION.json
```

See [REPRODUCE.md](REPRODUCE.md) for workspace restoration and GPU commands, [checkpoints/README.md](checkpoints/README.md) for large weights, and [UPLOAD_CN.md](UPLOAD_CN.md) for the GitHub handoff.

This archive contains no new training run, inference run, git commit, or upload. The portable audit checks existing outputs; it does not demonstrate fresh GPU reproduction.

## Scope and limitations

- These compression experiments were evaluated on validation200. They do **not** include fixed GSM8K test / GSM-Hard / SVAMP results. Existing ID/OOD results for other project models cannot be relabeled as results for these arms.
- The B1 step-level export is included. Equivalent decoded step-level exports for the reduced-step arms were not produced by these diagnostic experiments.
- Results use a single seed, a small repeatedly inspected validation set and a low-accuracy baseline. They support a negative result for this configuration, not a general impossibility claim about latent compression or statistical equivalence between methods.
- B2/B3, pairing, GRPO, and proposed but unrun v1 compression methods are outside this archive's result scope. The project's main v1 baseline is unchanged.
