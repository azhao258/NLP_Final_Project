# B1 inference-only early exit

SMOKE ONLY; not scientific results.

| Steps | Correct | Retained / B1 correct | Lost | Gained | NLL delta vs4 | Mean ms | Paired speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2/6 | 2/2 | 0 | 0 | 0.000000 | 188.79 | 1.000x |
| 3 | 2/6 | 2/2 | 0 | 0 | -0.069410 | 172.30 | 1.097x |
| 2 | 2/6 | 2/2 | 0 | 0 | -0.026134 | 154.04 | 1.222x |

Latency: per-question median of 3 repeats, then mean across questions. GPU-synchronized prefill + latent + greedy answer; excludes loading, tokenization, decoding, NLL and explanations.
NLL: teacher-forced numeric answer suffix including EOS, after the fixed answer prefix; positive delta is worse. This is auxiliary evidence, not free-generation accuracy.
Inspect paired.csv and retained/lost/gained IDs in summary.json. Equal totals can hide different solved questions.
Exploratory reused validation set; low baseline accuracy and one checkpoint. No equivalence/non-inferiority claim, no automatic training decision. Early-exit failure does not rule out matched shorter-budget training.
