# Week 1 Pitch: Shrenik Jain (@jainshrenik27)

## 1. My question
How far can `Qwen/Qwen2.5-1.5B-Instruct` be shrunk before its Python coding accuracy on MBPP collapses, and can sampling up to 64 tries guided by a single visible unit-test verifier recover 16-bit accuracy on the same memory and time budget?

## 2. Model

| | |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Why this one | Fits comfortably on a free Colab T4 even at 16 bits (3.09 GB weights, 3.11 GB peak VRAM in `hello.ipynb`); has official GGUF (Q8_0 down to Q2_K), GPTQ, and AWQ checkpoints; emits clean fenced code blocks in greedy mode |
| Quantization methods I'll compare | `bitsandbytes` (8-bit, NF4) and GGUF k-quants (`Q8_0` down to `Q2_K`) plus plain `rtn` baselines in Stage 1; official AWQ / GPTQ via vLLM in Stage 2 |
| Bit-widths | 16, 8, 6, 5, 4, 3, 2 |

## 3. Task and data

| | |
|---|---|
| Task | Writing short standalone Python functions from natural-language specifications (`mbpp`) |
| Dataset and link | Sanitized MBPP test split (`task_id` 11–510, [google-research/mbpp](https://github.com/google-research/google-research/tree/master/mbpp)) |
| Licence | CC BY 4.0 (permits research use with attribution) |
| How an answer is checked | Ground-truth `check()` executes the extracted ` ```python ` block against all hidden unit tests in an isolated subprocess; `verify()` runs only the single unit test shown in the prompt (realistic verifier without hidden answers) |
| My 200 problems | 200 problems sampled with `seed=0` and frozen in `week2/problems.jsonl` |

## 4. Metric
Accuracy in `results.csv` is the fraction of the 200 frozen problems that pass **all** hidden unit tests (`check()`). In Stage 2 (Week 4–5), I will measure `first` (pass@1), `majority` (most frequent extracted code hash), `verifier` (randomly picking a sample that passes the visible test `tests[0]`), and `oracle` (`pass@k` coverage across $k \in \{1, 2, 4, 8, 16, 32, 64\}$).

## 5. Hypothesis
`Qwen2.5-1.5B-Instruct` will hold near-16-bit MBPP accuracy down to `Q4_K_M`, then fall off sharply at 3 bits (`Q3_K_M`) due to off-by-one logic, missing edge-case handling, and syntax/indentation breaks; however, because MBPP has a deterministic unit-test verifier, `verifier@16` at 3–4 bits will beat greedy 16-bit accuracy (`verifier` closely tracking `oracle` coverage). Code has strict syntactic constraints, so low-bit noise should cause more outright failures than in prose—yet valid solutions should still appear across 16–64 stochastic samples (`T=0.7`) and be cleanly separable by the visible unit test.

## 6. Risks and plan B
- **16-bit baseline accuracy too low or code extraction fails** (e.g., model ignores ` ```python ` fences or forgets imports). *Plan B:* inspect the 8-problem Week 2 preview carefully; if 16-bit accuracy on `mbpp` is below ~20%, switch to `Qwen/Qwen2.5-3B-Instruct` (using 4-bit as the top config if needed) or tighten extraction in a subclass.
- **T4 GPU quota / vLLM install issues in Week 4** (`64` samples × `200` problems × `3` precisions). *Plan B:* run timing on 20 problems first, generate the smallest quantized model first, and fall back to `backend="hf"` with `N_SAMPLES=16` or `32` if vLLM fails to install.
- **Executing model-generated code safely:** run `mbpp` evaluations strictly inside Colab/Kaggle sandboxes, never directly on a local machine with personal files.

## 7. Compute plan
Google Colab free **Tesla T4** GPU (connected via Antigravity / Colab).
- **Week 2:** ~30–45 minutes T4 GPU for 4 greedy configurations (`fp16`, `bnb-8bit`, `bnb-4bit`, `gguf-q4_k_m`).
- **Week 3:** ~30 minutes T4 GPU for the remaining GGUF + `rtn` sweep (`Q8_0` to `Q2_K`).
- **Week 4:** ~2–3 hours T4 GPU using vLLM for $k=64$ samples across 3 precisions (to be calibrated with a 20-problem timing run first).

## 8. What the Week 1 lab taught me
In `bits_you_can_see.ipynb`, the digits MLP held steady through 4–5 bits before collapsing at 3 bits (0.904) and 2 bits (0.202 per-tensor vs. 0.565 per-channel), showing how per-channel scaling protects weights against outliers—the same principle behind GGUF k-quants' per-block scales. In `hello.ipynb` on a T4 GPU, `Qwen2.5-1.5B-Instruct` shrank from 3.09 GB (16-bit) to 1.12 GB (4-bit NF4, still above the naive 0.77 GB because embeddings stay in 16-bit and NF4 stores block scales), while batch-1 speed actually dropped (`26.3` → `20.9` tok/s, and `6.5` tok/s in 8-bit) due to dequantization overhead—confirming why Stage 2 needs vLLM and must measure real wall-clock time and KV-cache memory, not just weight size.
