# GPT-6 Final Report — Modern Architecture & FineWeb-Edu Pretraining

**Final Model Name:** `gpt6_full`  
**Branch:** `feature/gpt4-architecture-experiments`  
**Training Hardware:** Google Colab Tesla T4 GPU (FP16 AMP + Drive auto-resume); verified locally on CPU  
**Completion Date:** 2026-11-26  
**Status:** COMPLETED & VERIFIED  

---

## 1. Motivation & Architecture Ablation

GPT-5 (`gpt5_full`, `3.48M` params) showed strong TinyStories fluency, but revealed two structural limits:
1. `Whitespace` BPE split words with spaces on decode (`"na ked"`, `"bo ss y"`).
2. TinyStories pulled every prompt into `"Tom & Lily"` children's stories.

GPT-6 modernizes the tokenizer, Transformer blocks, sampling, and dataset:
- **Byte-Level BPE (`8,192` vocab):** Lossless byte encoding/decoding with `<|endoftext|>` document boundaries and zero `[UNK]` tokens.
- **Controlled Architecture Ablation on `FineWeb-Edu` (`2,000` steps, `batch_size=32`, `T=256`, `lr=6e-4` cosine):**

| Variant | Architecture | Params | Time (s) | Min Val Loss | Eval Loss | Eval PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gpt6_ablation_classic` | LayerNorm + GELU + LearnedPos + Untied | 9,007,104 | 174.41 | 5.2509 | 5.2212 | 185.1541 |
| **`gpt6_ablation_modern`** | **RMSNorm + SwiGLU + RoPE + Tied (`std=0.02`)** | **6,849,792 (-24%)** | **149.15 (-14%)** | **4.5499** | **4.5410** | **93.7872 (-49.3%)** |

*(Note: The ablation also caught and fixed a critical initialization bug where PyTorch's default `nn.Embedding` `N(0, 1)` variance caused tied-weight logits to start at loss `238.40` before switching to `std=0.02`.)*

---

## 2. Final GPT-6 (`gpt6_full`) Specifications

| Component | Setting |
| :--- | :--- |
| **Model Class** | `src.model.gpt.GPT` |
| **Layers / Dim / Heads / FFN** | `8` layers / `384` dim / `6` heads ($d_k = 64$) / `1024` SwiGLU |
| **Normalization / Positional** | `RMSNorm` / `RoPE` + SDPA |
| **Embeddings** | Tied input/output (`tie_weights: true`, `std=0.02`) |
| **Context Length / Vocab** | `256` tokens / `8,192` Byte-Level BPE |
| **Trainable Parameters** | **17,320,320** |
| **Dataset** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`), `uint16` memmap `.bin` |
| **Train / Val Splits** | `163,036` train docs (`200,000,096` tokens) / `2,000` held-out val docs (`2,571,135` tokens) |
| **Training Budget** | `25,000` steps × `32` × `256` = **`204,800,000` token positions** (FP16 AMP, `lr=6e-4` cosine, `warmup=500`, `grad_clip=1.0`) |

---

## 3. Evaluation & Generation Samples

- **Sampled Validation Evaluation (`100` batches × `32` × `256` = `819,200` tokens, `eval_seed=10042`):**
  - **Evaluation Loss:** **`3.5032`**
  - **Evaluation Perplexity:** **`33.2221`** *(on general educational web text, `V=8192`)*
- **Samples (`temperature=0.8`, `top_k=40`, `top_p=0.95`, `repetition_penalty=1.15`):**
  - `"The history of science"` → *"The history of science and math have been explored at the university level. Some of the students, like Hume, are now familiar with it as a subject-based approach to science..."*
  - `"In Python, a function"` → *"In Python, a function that is created by the element of a variable is called \"strictly oriented\" or \"differential\"..."*
  - `"The history of the internet"` (local CPU `scripts/chat.py`) → *"The history of the internet are very similar to that in the general language. Some of the most common is the Taliban, as it is more generally used when a single link or password is given by a certain number of people at this point. The Internet is one example of how it works and what it should"*

---

## 4. Artifact Paths & Checksums

- **Checkpoint:** [`checkpoints/gpt6_full/gpt6_full_baseline.pt`](../../../checkpoints/gpt6_full/gpt6_full_baseline.pt) (`207,985,001` bytes, `step=25000`, `17,320,320` params)  
  SHA-256: `ab08f4e87543f94f448c17c6d39f6c4cfeed8369560c2c801e1715424d85a55a`
- **Config:** [`experiments/gpt6/configs/gpt6_full.yaml`](../configs/gpt6_full.yaml)
- **Tokenizer:** [`data/fineweb_edu/fineweb_bpe_8192.json`](../../../data/fineweb_edu/fineweb_bpe_8192.json)
- **Dataset Manifest:** [`data/fineweb_edu/dataset_manifest.json`](../../../data/fineweb_edu/dataset_manifest.json)
- **Evaluation JSON:** [`experiments/gpt6/results/gpt6_full_eval.json`](gpt6_full_eval.json)

