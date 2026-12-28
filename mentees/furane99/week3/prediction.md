# Prediction for Stage 2: Vatsal Kabra (@furane99)

## Configurations I will sample

I will sample three configurations spanning the baseline, the lowest k-quant that stayed coherent, and the k-quant cliff:

- `fp16` (16.00 bpw, 3.087 GB — reference baseline, greedy accuracy 0.100)
- `gguf-q3_k_m` (4.16 bpw, 0.924 GB — last k-quant with no significant drop vs FP16, greedy accuracy 0.080)
- `gguf-q2_k` (3.39 bpw, 0.753 GB — the k-quant cliff, greedy accuracy 0.015)

## Predictions

| Configuration | Greedy accuracy (from Stage 1) | My guess: majority vote at k = 64 | My guess: any of 64 right (coverage) |
|---|---:|---:|---:|
| `fp16` | 0.100 | 0.16 | 0.45 |
| `gguf-q3_k_m` | 0.080 | 0.13 | 0.36 |
| `gguf-q2_k` | 0.015 | 0.03 | 0.14 |

## The break-even guess

I expect **`gguf-q3_k_m` majority vote to beat `fp16` greedy (0.100) around k = 16 to k = 32**, and to stay slightly ahead at k = 64 (around 0.13 vs 0.10) while still using less theoretical memory (`1.82 GB` at k = 64 vs `3.10 GB` for `fp16` at k = 1). I **do not** expect `gguf-q2_k` majority vote to ever catch `fp16` greedy at any k ≤ 64 — even with 64 tries, its median reply will likely still be truncated or repeating garbage. Note that under Hugging Face dequantized loading, neither GGUF config actually saves VRAM at runtime (`4.626 GB` peak at k = 1), so any real memory win in Stage 2 assumes packed weights (for example via vLLM or llama.cpp).

## Why

In Stage 1, errors across my 11 single greedy runs were surprisingly noisy rather than systematically wrong on the same problems: **67/200 (33.5%)** unique questions were solved by *at least one* configuration, yet **0/200** were solved by all 11. Even just `fp16` and `gguf-q3_k_m` only overlapped on 6 solved problems. That high variance tells me sampling at T = 0.7 should push **oracle coverage (pass@64)** way above greedy for `fp16` (guess 0.45) and `gguf-q3_k_m` (guess 0.36).

However, **majority vote** will lag far behind coverage because the model often makes the *same* plausible setup mistake or skips steps entirely (like the 10-vs-16 salad mistake that both `rtn-4` and `gguf-q5_k_m` made in `failures.csv`), so wrong short guesses will share votes and drown out rare correct derivations. On `gguf-q2_k`, 189/200 greedy replies hit 512 tokens and 72/200 had no extractable number at all, including two infinite-zero loops. Sampling can occasionally break a repetition loop and land a right number (hence my 0.14 coverage guess), but once most samples are unextractable or garbled, majority vote will hover near 0.03 — well below `fp16` greedy.
