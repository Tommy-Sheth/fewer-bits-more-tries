# Week 1 Pitch: Hardik Mirg (@hardik-mirg)

## 1. My question
How far can `Qwen/Qwen2.5-Coder-3B-Instruct` be shrunk before its Python solutions on MBPP fail unit tests, and can multiple tries at 3 or 4 bits match one try at 16 bits within the same memory and time budget?

## 2. Model

| | |
|---|---|
| Model | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| Why this one | Fits comfortably on a free T4 GPU even at 16 bits (about 6 GB weights), leaving headroom for KV cache and batched sampling; code-specialized for a strong MBPP baseline; official GGUF (Q8_0 to Q2_K), AWQ, and GPTQ checkpoints are available |
| Quantization methods I'll compare | GGUF k-quants (`Q8_0` down to `Q2_K`) and bitsandbytes NF4 in Stage 1; official AWQ and GPTQ-Int4 checkpoints join in Stage 2 (if running with vLLM) |
| Bit-widths | 16, 8, 6, 5, 4, 3, 2 |

## 3. Task and data

| | |
|---|---|
| Task | Writing short Python functions that satisfy a problem description and pass unit tests |
| Dataset and link | MBPP (Mostly Basic Python Programming), built into the repo harness (`common/harness/tasks.py`) |
| Licence | CC BY 4.0, as listed in the repo `README.md` |
| How an answer is checked | Automatic execution against MBPP unit tests (extracting the Python code block and running both the visible test verifier and the full test suite) |
| My 200 problems | 200 problems drawn from MBPP with fixed seed `0` and frozen by the Week 2 notebook in `week2/problems.jsonl` |

## 4. Metric
Accuracy (pass@1): the fraction of the 200 problems whose generated Python code passes all unit tests. In Week 4: coverage (`pass@k`), verifier-selected accuracy (picking the sample that passes the visible test), and the gap between them.

## 5. Hypothesis
MBPP accuracy will stay close to the 16-bit baseline down to 4 bits, then drop sharply by 3 bits, with syntax errors, malformed code blocks, and subtle edge-case bugs breaking first. Code generation requires exact token-level formatting and multi-step logic, which amplifies rounding noise.

## 6. Risks and plan B
- **Slow runtime or VRAM pressure at 3B with 64 samples in Week 4.** *Plan B:* use `vllm` for faster batched generation, or drop to 32 samples per problem or switch to `Qwen/Qwen2.5-Coder-1.5B-Instruct` if Kaggle quota runs tight.
- **Formatting drift or a noisy baseline.** *Plan B:* log syntax and extraction failures separately from logic failures in Week 3's `failures.csv` so formatting issues do not hide the real quality cliff.

## 7. Compute plan
Kaggle (free T4 GPU, about 30 GPU hours a week; Google Colab T4 as backup).
- **Week 2:** about 1 to 1.5 GPU hours (timed on the first run to refine Week 4's estimate).
- **Week 4:** 3 bit-widths × 200 problems × 64 samples, roughly 4 to 6 GPU hours.

## 8. What the Week 1 lab taught me
On the digits classifier, both per-tensor and per-channel quantization held steady until 4 bits and dropped sharply at 3 bits (about 90.4% to 90.6% vs. 97.6% float), while firmware collapsed to 26.7% at 2 bits compared with 56.5% for Python per-channel because fixed-point power-of-two grids are much less forgiving than floating-point scales. On PYNQ-Z2 estimates, 4 bits was the clear sweet spot (76% LUT use, fitting on the board while keeping 94.1% firmware accuracy). In `hello.ipynb`, 4-bit NF4 on a T4 beat 16-bit in both speed (19.2 vs. 13.2 tok/s) and score (4/5 vs. 2/5) at only 1.12 GB, showing that lower precision can win on both memory and latency. The real question for `Qwen2.5-Coder-3B-Instruct` is where the quality cliff hits on code and whether extra verified tries pay back what is lost.
