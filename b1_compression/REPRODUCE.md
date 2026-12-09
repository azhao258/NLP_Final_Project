# Verify and restore the historical experiments

## 1. Inspect without model assets

From the repository root, with Python 3.10 or newer:

```bash
python b1_compression/verify_bundle.py --output b1_compression/VERIFICATION.json
```

The verifier uses only Python's standard library. It checks bundle hashes, historical source locks, fixed split identities, matching training controls, final update counts, predictions, timings and paired statistics. It uses the archived numeric answer-extraction logic. It does not train or load a model.

## 2. Restore into a new directory

```bash
python b1_compression/prepare_workspace.py --output ../b1_compression_runtime
```

The destination must not exist. This command validates the bundle first and restores the source tree, `e3/data/`, archived B1 validation and archived early-exit validation under the original relative paths. It leaves the current repository and its active baseline unchanged.

Preserve snapshot bytes. Historical preflight checks intentionally reject changed source, data and weight hashes. The included `.gitattributes` prevents Git line-ending conversion for the frozen files. Old absolute server paths in logs are provenance and are not new local destinations.

## 3. Restore external assets and environment

Use [checkpoints/manifest.json](checkpoints/manifest.json) to restore these original files into the new runtime directory:

| Runtime path | Required for |
|---|---|
| `e3_runs/shared_init.pt` | Historical preflight and training from the shared initialization |
| `baseline_tuning_runs/b1/last.pt` | Frozen B1 and early-exit evaluation |
| `latent_two_runs/two/last.pt` | Evaluation of the archived two-step model |
| `assets/gpt2/*` | Model/tokenizer assets used by all three experiments |

The GPT2 manifest is `source_snapshot/assets/manifest.json`. Its GPT2 entries specify repository `openai-community/gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, filenames and SHA-256 hashes. Restore the `assets/gpt2/` files only; unrelated entries in the historical manifest are not needed by these experiments. The original full GSM8k-Aug download is unnecessary because the exact train and validation slices are included.

The recorded runtime was Linux, NVIDIA RTX A6000, CUDA 12.6, PyTorch 2.7.1+cu126, Transformers 4.52.4 and PEFT 0.15.2. The original pip freeze is preserved in `results/b1/training/environment_83f417f100804194b1716ec0e885b7f6.txt`; two-step session environments are in its training directory. Use the recorded environment for GPU reproduction rather than upgrading the frozen implementation. The portable audit was tested separately on Python 3.12 and does not require this GPU environment.

The archived two-step checkpoint evaluator enforces equality with the recorded runtime, including the GPU name and full package/CUDA versions. Both compression evaluators also enforce B1 output-token parity with the archive. They intentionally stop on mismatches; these commands are not a claim that arbitrary GPU environments can replay the archived experiment unchanged. Preflight also requires exactly one visible GPU; on Linux, select it before running:

```bash
export CUDA_VISIBLE_DEVICES=0
```

Historical `--no-weights` / `require_weights=False` preflight options still inspect GPT2 assets. They are not substitutes for the asset-free archive verifier.

Some preserved historical helpers, notably `baseline_tuning/run_checks.py`, also inspect older v1/v2/v3 results outside this archive. Use the commands documented here as the supported entry points; retaining a helper for provenance does not make every historical command self-contained.

## 4. Evaluate archived checkpoints

Run the following in the restored runtime directory after supplying assets. All evaluation outputs are new directories; do not overwrite archived outputs.

```bash
python baseline_tuning/evaluate.py --variant b1 --checkpoint baseline_tuning_runs/b1/last.pt --output reproduced/b1_validation
python latent_exit/run.py --checkpoint baseline_tuning_runs/b1/last.pt --b1-validation baseline_tuning_runs/b1_validation --output reproduced/early_exit
python latent_two/evaluate.py --checkpoint latent_two_runs/two/last.pt --b1 baseline_tuning_runs/b1/last.pt --early-exit latent_exit_runs/validation200 --output reproduced/two_step_comparison
```

Run these sequentially on one otherwise idle GPU. Each compression evaluation already interleaves its own arms and performs three repeats. New timings will depend on the machine; compare arms within the new session.

The two-step evaluator deliberately checks the **archived** early-exit reference hashes. Keep `latent_exit_runs/validation200/` intact rather than replacing it with the new early-exit run. The new evaluation output is written under `reproduced/`.

## 5. Retrain only if desired

Training is not needed to audit or publish the archived results. For a fresh training replication, keep the same original initialization, slices, order, seed, configuration and update budget:

```bash
python baseline_tuning/train.py --variant b1 --output reproduced/b1_training
python latent_two/train.py --output reproduced/two_step_training
```

Both default to `e3_runs/shared_init.pt`. Do not initialize two-step training from `baseline_tuning_runs/b1/last.pt`. The original two-step run tested a pause/resume at update 2; `latent_two/run_training.sh` preserves that workflow. A continuous run above uses the same 750-update budget, but is not a replay of the two original execution sessions.

To reproduce the pause/resume workflow instead of the continuous two-step command, use a fresh output directory:

```bash
python latent_two/train.py --output reproduced/two_step_training --pause-at 2
python latent_two/train.py --output reproduced/two_step_training --resume
```

Choose one training workflow. Do not run the historical shell launcher against a restored `latent_two_runs/two/` directory containing archived weights; it deliberately refuses an existing training destination.

Evaluate new weights in fresh directories:

```bash
python baseline_tuning/evaluate.py --variant b1 --checkpoint reproduced/b1_training/last.pt --output reproduced/retrained_b1_validation
python latent_two/evaluate.py --checkpoint reproduced/two_step_training/last.pt --b1 baseline_tuning_runs/b1/last.pt --early-exit latent_exit_runs/validation200 --output reproduced/retrained_two_step_comparison
```

The latter comparison uses the frozen original B1 control. Fresh training is a replication, not a replacement for the archived checkpoint hashes, and identical metrics are not guaranteed across numerical environments. Keep new outputs separate from this historical archive.
