# B1 inference-only early exit

Same frozen B1 checkpoint; fixed validation200; no parameter updates.

| Steps | Correct | Retained / B1 correct | Lost | Gained | NLL delta vs4 | Mean ms | Paired speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12/200 | 12/12 | 0 | 0 | 0.000000 | 235.48 | 1.000x |
| 3 | 6/200 | 4/12 | 8 | 2 | 0.013028 | 215.71 | 1.098x |
| 2 | 6/200 | 4/12 | 8 | 2 | -0.005828 | 193.74 | 1.219x |

Latency: per-question median of 3 repeats, then mean across questions. GPU-synchronized prefill + latent + greedy answer; excludes loading, tokenization, decoding, NLL and explanations.
NLL: teacher-forced numeric answer suffix including EOS, after the fixed answer prefix; positive delta is worse. This is auxiliary evidence, not free-generation accuracy.
Inspect paired.csv and retained/lost/gained IDs in summary.json. Equal totals can hide different solved questions.
Exploratory reused validation set; low baseline accuracy and one checkpoint. No equivalence/non-inferiority claim, no automatic training decision. Early-exit failure does not rule out matched shorter-budget training.
