# Tiny-GPT Project Summary (GPT-1 through GPT-6)

This document summarizes the progression of all model versions in the Tiny-GPT PyTorch project. **`gpt6_full` (Modern Architecture on FineWeb-Edu)** is the final general-purpose project model, and **`gpt5_full`** is the final TinyStories-domain model.

## Progression Overview

| Version | What Changed | Intended Demonstration | Key Architecture & Training Settings | Main Evaluation Result |
| :--- | :--- | :--- | :--- | :--- |
| **GPT-1** | Initial baseline | End-to-end Transformer training from scratch | Char (`V=89`), `L=2, D=32, H=4, FFN=128, T=64`, `33,305` params, `1,000` steps | Eval loss `~2.4250`, PPL `~11.3026` (char) |
| **GPT-2** | Training steps (`1k → 5k`) | Effect of longer optimization on fixed architecture | Same as GPT-1 (`33,305` params), `5,000` steps | Eval loss `2.0488`, PPL `7.7588` (char) |
| **GPT-3** | Subword BPE tokenizer (`V=512`) | Subword tokenization vs character-level modeling | BPE (`V=512`), `L=2, D=32, H=4, FFN=128, T=64`, `60,800` params, `5,000` steps | Eval loss `3.8975`, PPL `49.2796` (`V=512`) |
| **GPT-4 (`E1`)** | Depth scaling (`L=2, 3, 4, 6`) | Effect of Transformer depth under fixed `D=32, V=512` | `L=6` (`E1-C`): `111,616` params, `4,500` train docs, `5,000` steps (`5.12M` tokens) | `L=2`: `3.9121` (`50.00`) → **`L=6`: `3.7625` (`43.0553`)** (`V=512`) |
| **GPT-5 (`gpt5_full`)** | Quality Mode sweep + full `1.87 GB` TinyStories + cosine LR | Coherent multi-sentence TinyStories generation via capacity & full-corpus scaling | `L=6, D=192, H=6, FFN=768, T=128, V=2048`, `3,482,624` params, `495M` tokens, `30,000` steps (`122.88M` tokens) | Eval loss `1.9689`, PPL `7.1628` (`V=2048`, TinyStories) |
| **GPT-6 (`gpt6_full`, Final)** | **Byte-Level BPE (`V=8192`) + RoPE + RMSNorm + SwiGLU + Tied Weights + `FineWeb-Edu`** | Modern LLM architecture ablation (`-49.3%` PPL vs classic) + general educational web pretraining | `L=8, D=384, H=6, FFN=1024, T=256, V=8192`, **`17,320,320` params**, `200M` tokens (`FineWeb-Edu`), `25,000` steps (`204.8M` tokens) | **Eval loss `3.5032`, PPL `33.2221`** (`V=8192`, FineWeb-Edu) |

## Final Project Models

- **General Web Model (GPT-6):** [`checkpoints/gpt6_full/gpt6_full_baseline.pt`](../checkpoints/gpt6_full/gpt6_full_baseline.pt) ([`GPT6_report.md`](../experiments/gpt6/results/GPT6_report.md))
- **TinyStories Model (GPT-5):** [`checkpoints/gpt5_full/gpt5_full_baseline.pt`](../checkpoints/gpt5_full/gpt5_full_baseline.pt) ([`GPT5_report.md`](../experiments/gpt5/results/GPT5_report.md))
