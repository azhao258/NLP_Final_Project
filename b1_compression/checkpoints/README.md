# External checkpoints

Large weights are not included in ordinary Git files. `manifest.json` identifies the three exact originals, their sizes, hashes, current local paths and runtime restoration paths. All three were rehashed successfully during this packaging pass. Their original checkpoint contents were not converted or modified.

| Checkpoint | Purpose | Approximate size |
|---|---|---:|
| `shared_init.pt` | Shared original initialization, including RNG state | 1.08 GB |
| B1 `last.pt` | Four-step baseline and both early-exit variants | 2.23 GB |
| Two-step `last.pt` | Model trained from the original initialization at K=2 | 2.23 GB |

The local source root is `server_backup_weights_20261126/` in the original project. There is no separate three-step or two-step early-exit checkpoint.

For a public release, use distinct names such as `shared_init.pt`, `b1_last.pt`, and `two_step_last.pt`, or split archives into numbered parts as in the project's existing E5 release workflow. Publish the part checksums and instructions to reconstruct the files. Verify the reconstructed full-file SHA-256 against this manifest before evaluation.

The manifest's `download_url` fields are intentionally null because this packaging task did not publish release assets. Add real URLs after uploading; retain the full-file hashes and restoration paths. If you modify the manifest after release, update the corresponding entry in the bundle's `MANIFEST.json` and rerun the verifier.

GPT2 base/tokenizer assets are separate from these three checkpoints. Their pinned identities are in `source_snapshot/assets/manifest.json` and their runtime destination is `assets/gpt2/`.
