# GPT-5 & GPT-6: Simple Guide, Hyperparameter Tuning, and Performance

This document explains in **simple points** what was done to **GPT-5** and **GPT-6**, what each hyperparameter means, how we tuned them, how well both models perform, and what they are good (and not good) at.

---

## 1. Hyperparameters Explained in Simple Points

Think of hyperparameters as the **settings you choose before training starts**. Changing them controls how smart, fast, and stable the model is.

### Architecture Hyperparameters (Model Size & Brain Structure)
- **`num_layers` (Layers):** How many Transformer blocks are stacked on top of each other. More layers = deeper reasoning, but slower training.
- **`embedding_dim` (`D`, Width):** How many numbers represent each token's meaning. Larger `D` = richer memory for concepts and grammar.
- **`num_heads` (Attention Heads):** How many different things the model can pay attention to at the same time in each layer (e.g., grammar, subject, context).
- **`feed_forward_dim` (`FFN`):** The size of the thinking/memory layer inside each Transformer block (usually `~2.7×` to `4×` `embedding_dim`).
- **`max_context_length` (`T`, Context Window):** How many tokens the model can look back at once (`128` or `256` tokens). Longer context = remembers more of the story/article, but uses more GPU memory.
- **`vocab_size` (`V`, Vocabulary):** How many unique token pieces the tokenizer knows. Larger vocab = whole words stay intact instead of breaking into tiny pieces.
- **`tie_weights` (Weight Tying):** Reuses the same lookup table for input tokens and output predictions. Saves millions of parameters!

### Training Hyperparameters (How the Model Learns)
- **`train_steps` (Steps):** How many times the model updates its weights.
- **`batch_size` (Batch Size):** How many text chunks the model reads together in one step (`16` or `32`). Larger batches give smoother, steadier learning.
- **`learning_rate` (`lr`):** How big each weight update is. Too high = unstable/diverges; too low = learns too slowly.
- **`lr_schedule: cosine` + `warmup_steps`:** Starts with a tiny learning rate for the first `warmup_steps` (to avoid early instability), then smoothly lowers `lr` like a cosine curve so the model settles cleanly.
- **`grad_clip` (`1.0`):** Caps sudden huge gradients so training never explodes.
- **`use_amp` (FP16 Mixed Precision):** Uses 16-bit math on GPU where safe, making Colab T4 training ~2×–3× faster.

### Generation Hyperparameters (How the Model Writes Answers)
- **`temperature` (`0.8`):** Controls creativity. Lower (`0.5`) = safer/repetitive; higher (`1.0`) = more creative/random.
- **`top_k` (`40`):** Only lets the model pick from the top `40` most likely next tokens (cuts off weird/nonsense words).
- **`top_p` (`0.95`):** Picks from the smallest group of likely tokens whose probabilities add up to `95%`.
- **`repetition_penalty` (`1.15`):** Slightly penalizes words already used recently so the model doesn't get stuck repeating phrases (`"bo ss y bo ss y"`).

---

## 2. What We Did to GPT-5 (TinyStories Specialist)

### A. Why We Upgraded GPT-5 Beyond the First Run
- **First GPT-5 Baseline (`gpt5`):** We kept GPT-4's tiny `111,616`-parameter model (`6L, D=32, V=512, T=64`) and trained it on `100,000` TinyStories docs (`10.24M` tokens).
  - Perplexity improved from **`43.06`** (GPT-4) to **`34.92`** (`-18.89%`), proving more data helped.
  - **Problem:** `D=32` and `V=512` were still too small, so words split into fragments (`"b ab s"`, `"sm o o s"`).
- **Upgrades Built for Quality Mode:**
  - Upgraded `LanguageDataset` to support **`uint16` memory-mapped `.bin` files** so the entire `1.87 GB` TinyStories dataset streams with near-zero RAM.
  - Added **cosine LR schedule + warmup + gradient clipping**.
  - Trained a **`2,048`-vocab BPE tokenizer** (`data/gpt5/gpt5_tokenizer.json`).

### B. Hyperparameter Tuning Sweep (Colab T4 GPU, 100k docs, 4,000 steps)
We tested 4 configurations to find the best speed-vs-quality trade-off:

| Config | Layers / Dim / Context | Params | Time (s) | Min Val Loss | Eval Loss | Eval PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sweep_small` | `4L / D=128 / T=128`, `lr=6e-4` | 1,336,064 | 78.4 | 3.0103 | 3.0689 | 21.52 |
| **`sweep_medium` (Winner)** | **`6L / D=192 / T=128`, `lr=6e-4`** | **3,482,624** | **193.9** | **2.5662** | **2.6255** | **13.81** |
| `sweep_medium_lr3e4` | `6L / D=192 / T=128`, `lr=3e-4` | 3,482,624 | 193.5 | 2.9031 | 2.9735 | 19.56 |
| `sweep_ctx256` | `6L / D=192 / T=256`, `lr=5e-4` | 3,507,200 | 463.6 | 2.5849 | 2.6045 | 13.52 |

- **Why `sweep_medium` won:**
  - `lr=6e-4` beat `lr=3e-4` decisively (`13.81` vs `19.56` PPL in the same time).
  - `sweep_ctx256` was only `0.02` loss better than `sweep_medium`, but took **2.4× longer** (`463.6s` vs `193.9s`).

### C. Final GPT-5 (`gpt5_full`) Performance
- **Dataset:** Full `1.87 GB` TinyStories (`2,119,489` train docs = `495,064,409` tokens; `21,990` val docs = `4,982,949` tokens).
- **Training:** `30,000` steps (`122,880,000` token positions) in `1,454.67s` (~24.2 min) on T4 GPU.
- **Result:** `EvalLoss = 1.9689`, **`Perplexity = 7.1628`** (`409,600` evaluated tokens).
- **What GPT-5 is good at:**
  - Writing grammatical, multi-sentence children's stories with characters, dialogue, and story structure (e.g., `"Once upon a time, a little girl found..."`).
- **GPT-5 Limitations:**
  - **Whitespace BPE spacing artifacts:** Splits rare words with spaces (`"na ked"`, `"bo ss y"`).
  - **Narrow domain:** Pulls almost *any* prompt (even `"hello"`) back into `"Tom & Lily"` children's stories.
  - **Not a chat bot:** Completes text rather than answering questions.

---

## 3. What We Did to GPT-6 (Modern Architecture + FineWeb-Edu)

### A. Why We Built GPT-6
To fix GPT-5's spacing artifacts, children's-story bias, and older Transformer design, we modernized every layer of the stack:
1. **Modern Tokenizer:** Switched to **Byte-Level BPE (`8,192` vocab)** — encodes spaces inside tokens, handles any punctuation/Unicode/code with **0 `[UNK]` tokens**, and never inserts fake spaces inside words.
2. **Modern Transformer Architecture:**
   - **RoPE (Rotary Position Embeddings)** instead of learned positional embeddings + fast **SDPA/FlashAttention**.
   - **RMSNorm** instead of `LayerNorm`.
   - **SwiGLU** gated FFN instead of standard GELU FFN.
   - **Tied Embeddings** (`tie_weights: true`) with proper **`std=0.02`** initialization.
3. **Modern Sampling & Training:** Added `top_k`, `top_p`, and `repetition_penalty` to `generate.py`/`chat.py`, plus **FP16 AMP** and **Google Drive auto-resume** every `1,000` steps.
4. **General Dataset:** Switched from TinyStories to **`FineWeb-Edu`** (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) — real educational web articles, history, science, and programming text.

### B. Architecture Ablation (Classic vs Modern on `FineWeb-Edu`, 2,000 steps)
Before training the full GPT-6 model, we tested Classic vs Modern architecture head-to-head:

| Variant | Architecture | Params | Time (s) | Min Val Loss | Eval Loss | Eval PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gpt6_ablation_classic` | LayerNorm + GELU + LearnedPos + Untied | 9,007,104 | 174.41 | 5.2509 | 5.2212 | 185.15 |
| **`gpt6_ablation_modern`** | **RMSNorm + SwiGLU + RoPE + Tied (`std=0.02`)** | **6,849,792 (-24%)** | **149.15 (-14%)** | **4.5499** | **4.5410** | **93.79 (-49.3%)** |

- **Key Discovery:** The ablation also caught a critical PyTorch bug where `nn.Embedding`'s default `N(0, 1)` weights caused tied-weight logits to start at loss `238.40`. Fixing init to `std=0.02` cut perplexity **nearly in half** (`185.15 → 93.79`) with **24% fewer parameters** and **14% faster training**!

### C. Final GPT-6 (`gpt6_full`) Performance
- **Architecture:** `8L, D=384, H=6, FFN=1024 (SwiGLU), T=256, V=8192` → **`17,320,320` trainable parameters**.
- **Dataset:** `200,000,096` train tokens (`163,036` docs) + `2,571,135` val tokens (`2,000` docs) of `FineWeb-Edu`.
- **Training:** `25,000` steps (`204,800,000` token positions) with FP16 AMP, `lr=6e-4` cosine, `warmup=500`, `grad_clip=1.0`.
- **Result:** `EvalLoss = 3.5032`, **`Perplexity = 33.2221`** (`819,200` evaluated tokens).
- **What GPT-6 is good at:**
  - Clean, properly formatted English text with **zero word-splitting artifacts** (`"na ked"` is completely gone).
  - Continuing educational, science, history, and programming topics in realistic paragraph/article style.
- **GPT-6 Limitations:**
  - **Base model, not Chat-tuned (no SFT/RLHF):** Works best with article starters or `"Question: ...\nAnswer:"` prompts, not conversational `"hello"` chat.
  - **Small parameter budget (`17.3M`):** Generates fluent English, but cannot reliably recall exact facts or solve multi-step math (may invent plausible-sounding details).

---

## 4. GPT-5 vs GPT-6 Side-by-Side

| Feature | GPT-5 (`gpt5_full`) | GPT-6 (`gpt6_full`) |
| :--- | :--- | :--- |
| **Domain** | Children's stories (`TinyStories`, `1.87 GB`) | General educational web (`FineWeb-Edu`, `200M` tokens) |
| **Tokenizer** | `Whitespace` BPE (`V=2,048`) | **Byte-Level BPE (`V=8,192`)** |
| **Architecture** | Classic (`LayerNorm + GELU + LearnedPos`) | **Modern (`RMSNorm + SwiGLU + RoPE + Tied`)** |
| **Parameters** | `3,482,624` (`6L, D=192, T=128`) | **`17,320,320` (`8L, D=384, T=256`)** |
| **Eval Loss / PPL** | `1.9689` / `7.1628` *(TinyStories, `V=2048`)* | `3.5032` / `33.2221` *(FineWeb-Edu, `V=8192`)* |
| **Best Use Case** | Generating children's stories | General educational text completion & modern LLM architecture study |

---

## 5. Quick CLI Commands to Run Them

### Chat / Complete with GPT-6 (`gpt6_full`)
```powershell
python scripts/chat.py `
  --checkpoint checkpoints/gpt6_full/gpt6_full_baseline.pt `
  --config experiments/gpt6/configs/gpt6_full.yaml `
  --tokenizer data/fineweb_edu/fineweb_bpe_8192.json `
  --tokenizer_type subword `
  --device cpu `
  --max-new-tokens 100 `
  --temperature 0.8 `
  --top-k 40 `
  --top-p 0.95 `
  --repetition-penalty 1.15
```

### Chat / Complete with GPT-5 (`gpt5_full`)
```powershell
python scripts/chat.py `
  --checkpoint checkpoints/gpt5_full/gpt5_full_baseline.pt `
  --config experiments/gpt5/configs/gpt5_full_run.yaml `
  --tokenizer data/gpt5/gpt5_tokenizer.json `
  --tokenizer_type subword `
  --device cpu `
  --max-new-tokens 100 `
  --temperature 0.8 `
  --top-k 40 `
  --top-p 0.95 `
  --repetition-penalty 1.15
```

