# Matched two-step training vs frozen B1

One candidate, original shared_init, 2,000 training questions, 750 updates. Final checkpoint only.

| Arm | Correct | Retained /12 | Lost | Gained | Mean ms | Paired speedup |
|---|---:|---:|---:|---:|---:|---:|
| b1_4 | 12/200 | 12/12 | 0 | 0 | 241.62 | 1.000x |
| b1_2 | 6/200 | 4/12 | 8 | 2 | 197.90 | 1.220x |
| two_2 | 6/200 | 3/12 | 9 | 3 | 197.87 | 1.219x |

b1_4: B1 trained at four steps; b1_2: same B1 with early exit; two_2: trained and evaluated at two steps.
Timing: three interleaved repetitions per question, CUDA synchronized prefill + latent + greedy answer. Mean of per-question medians; paired speedup is the median of per-question ratios. Loading, tokenization, text decoding and analysis excluded.
Generation length can affect latency; retain answer lengths and raw repeats.
Upstream supervision changes automatically with K: K+1 slots (5 -> 3), excess equations merged into last slot. Loss factors and effective-slot averaging are unchanged.
Improvement over early exit alone does not establish accuracy comparable to B1. Even equal totals do not prove equivalence. Single seed and reused validation; no test-set access or automatic baseline replacement.
