# Hindi arithmetic and low-bit quantization: @furane99

**Question:** How does reducing the precision of Qwen2.5-1.5B-Instruct affect its accuracy, memory use and generation speed on Hindi arithmetic word problems?

**Model:** `Qwen/Qwen2.5-1.5B-Instruct`

**Task and evaluation:** Hindi grade-school arithmetic using the Hindi translation fields from the AI4Bharat Indic-GSM8K test split. The final numerical answer is checked by exact matching after normalising digits and number formatting.

## Progress

| Week | Status | Main files |
|---|---|---|
| 1 | Complete | [Week 1 experiments](week1/) · [project pitch](week1/pitch.md) |
| 2 | Complete | [Week 2 experiment](week2/) · [results](results.csv) |
| 3 | Complete | [Week 3 experiment](week3/) · [memo](week3/memo.md) · [prediction](week3/prediction.md) |
| 4 | Complete | [Week 4 experiment](week4/) · [coverage plot](week4/coverage.png) |
| 5 | Not started | Break-Even Point |
| 6 | Not started | Report and demo |

Week 2 compares FP16, BNB 8-bit, BNB NF4 4-bit and GGUF Q4_K_M on the same frozen 200 Hindi questions. Week 3 completes the sweep with `gguf-q8_0`, `gguf-q6_k`, `gguf-q5_k_m`, `gguf-q3_k_m`, `gguf-q2_k`, `rtn-4` and `rtn-3`, labels 30 failures, plots the quality cliff, and records numerical Stage 2 predictions in `week3/prediction.md`. Week 4 samples 16 replies per problem at temperature 0.7 with vLLM across `fp16`, `gguf-q3_k_m` and `gguf-q2_k` and compares coverage against majority vote.
