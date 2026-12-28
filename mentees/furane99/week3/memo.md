# Stage 1 memo: Vatsal Kabra (@furane99)

## Claim

On my frozen 200 Hindi Indic-GSM8K problems, **the quantization method matters more than the raw bit-width**: `Qwen2.5-1.5B-Instruct` keeps its weak baseline accuracy all the way down to `gguf-q3_k_m` (0.080 vs 0.100 at FP16, McNemar p = 0.5413) and only falls off the k-quant cliff at `gguf-q2_k` (0.015, p = 0.0005), whereas plain round-to-nearest (`rtn-4`) already collapses at **5.92 real bits per weight** (0.025, p = 0.0007).

## Evidence

![quality cliff](cliff.png)

All 11 configurations ran greedy decoding (`temperature = 0`, `max_new_tokens = 512`, `seed = 0`) on the exact same 200 Hindi questions (`indic_gsm8k_hi`). Week 2 (`fp16`, `bnb-8bit`, `bnb-4bit`, `gguf-q4_k_m`) ran on a Colab T4; the seven Week 3 configs ran on my local NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) using the exact same `common/harness` code.

- **FP16 baseline** (16.00 bpw, 3.087 GB): **20/200 = 0.100** (95% bootstrap CI `0.060–0.145`).
- **GGUF k-quant plateau**: `gguf-q8_0` (8.53 bpw) **0.100** (`0.060–0.145`, p = 1.0000), `gguf-q6_k` (6.59 bpw) **0.110** (`0.070–0.155`, p = 0.8388), `gguf-q5_k_m` (5.79 bpw) **0.120** (`0.075–0.170`, p = 0.5235), `gguf-q4_k_m` (5.03 bpw) **0.100** (`0.060–0.145`, p = 1.0000), and `gguf-q3_k_m` (4.16 bpw) **0.080** (`0.045–0.120`, p = 0.5413). None of these differ significantly from FP16.
- **GGUF cliff (`gguf-q2_k`)** (3.39 bpw, 0.753 GB): **3/200 = 0.015** (`0.000–0.035`), losing 20 problems FP16 solved and gaining 3 (**p = 0.0005**), with 189/200 replies hitting the 512-token cap.
- **RTN collapses much earlier**: `rtn-4` (5.92 bpw, 1.143 GB) drops to **5/200 = 0.025** (`0.005–0.050`, 17 lost vs 2 gained, **p = 0.0007**), and `rtn-3` (5.07 bpw, 0.979 GB) hits **0/200 = 0.000** (20 lost vs 0 gained, **p < 0.0001**). Directly paired against k-quants at similar or *fewer* bits per weight, `gguf-q4_k_m` beats `rtn-4` (20 vs 5, p = 0.0026) and `gguf-q3_k_m` beats `rtn-3` (16 vs 0, p = 0.000031).

## What breaks first

Using the notebook's automatic cliff rule (`rtn-4`, the highest bpw config with p < 0.05), I read all 30 failures in `failures.csv` (17 from `rtn-4`, topped up with 9 from `gguf-q5_k_m` and 4 from `rtn-3`):

- `other` — **9** (all `rtn-4`: bare 3–9 token wrong guesses with zero working, e.g. outputting `1600` on a `$1200` total investment problem or `14` instead of `32`).
- `method` — **7** (wrong setup or dropped term, mostly `gguf-q5_k_m`, e.g. computing `$3 + $2 = $5` correctly and then doing `$5 - $10 = -$5`).
- `stopped` — **6** (repetition or infinite-zero loops up to 512 tokens).
- `language` — **5** (4 `rtn-3` replies dissolving into garbled Devanagari/ASCII/Chinese noise, plus 1 `rtn-4` reply outputting `112.00 ड्राम` with a hallucinated currency word).
- `reading` — **3** (echoing an input number back, or `gguf-q5_k_m` misreading `एक-चौथाई` / one-quarter as `1/2`).
- `arithmetic` — **0** and `format` — **0**.

At 5–6 bits with k-quant, the model still writes fluent Hindi steps and mostly makes method or looping errors. When naive rounding hits 4 bits, it stops showing its work altogether (mean reply length drops from **138.9** tokens at FP16 to **60.1** tokens at `rtn-4`). By `rtn-3`, 198/200 replies hit the 512-token limit with unreadable text like `"You are a helpful assistant站长 : भार्EEDED..."` repeated until truncation.

## Surprise

The biggest surprise was how loudly low-bit failure broke the evaluation script itself. When `gguf-q2_k` first finished generating, `tasks.canonical_number()` crashed with `OverflowError: cannot convert float infinity to integer` because two `gguf-q2_k` replies emitted `'1'` or `'5'` followed by nearly 500 zeros. Checking `rtn-4` afterwards showed **10 replies** doing the exact same thing (every single one of `rtn-4`'s `None` extractions was an infinite-zero loop, like row 4 in `failures.csv`). I wrapped `last_number_answer` in an `OverflowError` check inside my notebook task adapter (leaving `common/` untouched) so those replies score as unextractable instead of crashing the run. I also noticed a quirk in how `run.py` computes `bits_per_weight` for bitsandbytes: `bnb-4bit` plots at 10.10 bpw (to the right of `bnb-8bit` at 9.21 bpw!) even though its `weights_gb` is only 1.122 GB, because `sum(p.numel() for p in model.parameters())` undercounts packed weights.

## Limitation

The main caveat is the **very low FP16 ceiling (10.0%, CI `0.060–0.145`)**. With only 20/200 correct at the baseline, there is a hard floor effect: small drops between 10% and 8% sit completely inside the ±4–5 percentage point noise band, so I cannot separate `q8_0`, `q6_k`, `q5_k_m`, `q4_k_m`, and `q3_k_m` on accuracy with 200 questions. That low baseline comes partly from Devanagari tokenization (350.1 tokens per prompt on average, inflating KV cache) and partly from the Hindi prompt phrasing (`अपनी गणना संक्षेप में करें`), which nudges this 1.5B model into skipping step-by-step work. Second, I had to split hardware between Week 2 (Colab T4) and Week 3 (local RTX 4060 Laptop GPU), so wall-clock times should not be compared across those two GPUs. Finally, Transformers **dequantizes every GGUF checkpoint to FP16 on load**: disk size shrinks from 3.087 GB (`fp16`) to 0.753 GB (`gguf-q2_k`), yet all five Week 3 GGUF runs used the exact same **4.626 GB** peak GPU memory (and `rtn-4` / `rtn-3` both used **4.158 GB** because RTN is fake-quantized in place). Only a packed runtime like llama.cpp or vLLM gets the memory savings.

## Cost

Using the model shape (`28` layers, `2` KV heads, `head_dim = 128`) and FP16's typical length (`350.1 + 138.9 = 489.0` tokens), the FP16 KV cache is `0.0140 GB` per reply (`0.112 GB` at k = 8, `0.897 GB` at k = 64). On paper, `gguf-q3_k_m` at k = 64 (`0.924 + 0.897 = 1.82 GB`) and even `gguf-q2_k` at k = 64 (`1.65 GB`) still fit well under `fp16` at k = 1 (`3.10 GB`), leaving comfortable room on a 16 GB T4.

| Config | Real bpw | File / stored weights (GB) | HF peak mem (GB) | Theoretical k = 1 (GB) | Theoretical k = 64 (GB) | Wall clock (s) | GPU |
|---|---:|---:|---:|---:|---:|---:|---|
| `fp16` | 16.00 | 3.087 | 3.630 | 3.10 | 3.98 | 428.5 | T4 |
| `gguf-q4_k_m` | 5.03 | 1.117 | 4.099 | 1.13 | 2.01 | 506.3 | T4 |
| `gguf-q3_k_m` | 4.16 | 0.924 | 4.626 | 0.94 | 1.82 | 345.8 | GeForce |
| `gguf-q2_k` | 3.39 | 0.753 | 4.626 | 0.77 | 1.65 | 426.5 | GeForce |

For Week 4 I will carry forward `fp16`, `gguf-q3_k_m`, and `gguf-q2_k` (keeping `gguf-q4_k_m` as a fallback note if `q2_k` proves too slow at 512 tokens per sample).
