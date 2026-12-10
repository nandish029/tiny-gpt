# Tiny-GPT (GPT-1 to GPT-6)

A PyTorch decoder-only language model project built from scratch, progressing across six generations — from a 33K-parameter character-level model on TinyStories (**GPT-1**) to a 17.3M-parameter modern Transformer (`RoPE + RMSNorm + SwiGLU + Tied Weights + Byte-Level BPE`) pretrained on `FineWeb-Edu` (**GPT-6**).

- **GitHub Repository (Code, Configs, Tests, Guides):** [`nandish029/tiny-gpt`](https://github.com/nandish029/tiny-gpt)
- **Hugging Face Hub (Trained Checkpoints & Tokenizers):** [`binod029/tiny-gpt`](https://huggingface.co/binod029/tiny-gpt)

---

## All 6 Models at a Glance

| Model | Params | Tokenizer | Dataset | Eval Loss / PPL | Best For |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **GPT-1** | `33,305` | Char (`V=89`) | TinyStories (4.5k docs) | `2.4250` / `11.30` *(char)* | Minimal end-to-end baseline (`1k` steps) |
| **GPT-2** | `33,305` | Char (`V=89`) | TinyStories (4.5k docs) | `2.0488` / `7.76` *(char)* | Longer training (`5k` steps) |
| **GPT-3** | `60,800` | Whitespace BPE (`V=512`) | TinyStories (4.5k docs) | `3.8975` / `49.28` *(V=512)* | Subword tokenization |
| **GPT-4 (`E1-C`)** | `111,616` | Whitespace BPE (`V=512`) | TinyStories (4.5k docs) | `3.7625` / `43.06` *(V=512)* | Depth scaling (`L=2 → 3 → 4 → 6`) |
| **GPT-5 (`gpt5_full`)** | `3,482,624` | Whitespace BPE (`V=2,048`) | TinyStories (Full `1.87 GB`, `495M` tokens) | `1.9689` / `7.16` *(V=2048)* | Coherent children's stories |
| **GPT-6 (`gpt6_full`)** | `17,320,320` | **Byte-Level BPE (`V=8,192`)** | **`FineWeb-Edu` (`200M` tokens)** | `3.5032` / `33.22` *(V=8192)* | General educational web text (`RoPE + RMSNorm + SwiGLU`) |

> **Deep Dives:** See [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md) and [`docs/GPT5_AND_GPT6_GUIDE.md`](docs/GPT5_AND_GPT6_GUIDE.md) for simple hyperparameter explanations, tuning sweeps, and architecture ablations.

---

## Quick Start: Using Any of the 6 Models from Hugging Face

### 1. Clone the Repo & Install Dependencies
```bash
git clone https://github.com/nandish029/tiny-gpt.git
cd tiny-gpt
pip install torch tokenizers pyyaml numpy huggingface_hub
```

### 2. Download & Run a Model

#### Option A — **GPT-6 (`gpt6_full`)** *(Recommended, General Educational Text)*
```bash
hf download binod029/tiny-gpt checkpoints/gpt6_full/gpt6_full_baseline.pt --local-dir .
hf download binod029/tiny-gpt tokenizers/fineweb_bpe_8192.json --local-dir .
hf download binod029/tiny-gpt configs/gpt6_full.yaml --local-dir .

python scripts/chat.py \
  --checkpoint checkpoints/gpt6_full/gpt6_full_baseline.pt \
  --tokenizer tokenizers/fineweb_bpe_8192.json \
  --config configs/gpt6_full.yaml \
  --tokenizer_type subword \
  --device cpu \
  --max-new-tokens 100 \
  --temperature 0.8 \
  --top-k 40 \
  --top-p 0.95 \
  --repetition-penalty 1.15
```
*Try prompts like:* `"Photosynthesis is the process by which plants"`, `"In Python, a function"`, or `"Question: Why is the sky blue?\nAnswer:"`.

---

#### Option B — **GPT-5 (`gpt5_full`)** *(TinyStories Children's Story Specialist)*
```bash
hf download binod029/tiny-gpt checkpoints/gpt5_full/gpt5_full_baseline.pt --local-dir .
hf download binod029/tiny-gpt tokenizers/gpt5_tokenizer.json --local-dir .
hf download binod029/tiny-gpt configs/gpt5_full.yaml --local-dir .

python scripts/chat.py \
  --checkpoint checkpoints/gpt5_full/gpt5_full_baseline.pt \
  --tokenizer tokenizers/gpt5_tokenizer.json \
  --config configs/gpt5_full.yaml \
  --tokenizer_type subword \
  --device cpu \
  --max-new-tokens 100 \
  --temperature 0.8 \
  --top-k 40 \
  --top-p 0.95 \
  --repetition-penalty 1.15
```
*Try prompts like:* `"Once upon a time, a little girl found"` or `"One sunny morning, Tim found"`.

---

#### Option C — **GPT-4 (`E1` Depth Scaling: `baseline`, `e1_a`, `e1_b`, `e1_c`)**
```bash
# Download the 6-layer E1-C model (or swap e1_c for baseline / e1_a / e1_b)
hf download binod029/tiny-gpt checkpoints/gpt4/e1_depth/e1_c/e1_c_baseline.pt --local-dir .
hf download binod029/tiny-gpt tokenizers/gpt3_tokenizer.json --local-dir .

python scripts/chat.py \
  --checkpoint checkpoints/gpt4/e1_depth/e1_c/e1_c_baseline.pt \
  --tokenizer tokenizers/gpt3_tokenizer.json \
  --config experiments/gpt4/e1_depth/configs/e1_c.yaml \
  --tokenizer_type subword \
  --device cpu \
  --max-new-tokens 50
```

---

#### Option D — **GPT-1, GPT-2, and GPT-3 (Canonical Baselines)**
Use the built-in manifest-verified downloader (`scripts/download_model.py`):
```bash
python scripts/download_model.py --model gpt1
python scripts/download_model.py --model gpt2
python scripts/download_model.py --model gpt3
```

Then run inference with `scripts/chat.py`:
```bash
# GPT-1 or GPT-2 (character-level)
python scripts/chat.py \
  --checkpoint checkpoints/gpt2/gpt2_baseline.pt \
  --tokenizer data/processed/tokenizer.json \
  --config configs/gpt2.yaml \
  --tokenizer_type char \
  --device cpu

# GPT-3 (512-vocab subword)
python scripts/chat.py \
  --checkpoint checkpoints/gpt3/gpt3_baseline.pt \
  --tokenizer data/processed/gpt3_tokenizer.json \
  --config configs/gpt3.yaml \
  --tokenizer_type subword \
  --device cpu
```

*(Tip: Pass `--prompt "Once upon a time"` for single-shot generation instead of interactive chat, or `--device cuda` if you have a GPU.)*

---

## Python API Example (Loading From Hugging Face Directly)

```python
import torch
import yaml
from huggingface_hub import hf_hub_download
from src.model.gpt import GPT
from src.tokenizer.subword import SubwordTokenizer
from src.generation.generate import generate

repo = "binod029/tiny-gpt"
ckpt_path = hf_hub_download(repo, "checkpoints/gpt6_full/gpt6_full_baseline.pt")
tok_path = hf_hub_download(repo, "tokenizers/fineweb_bpe_8192.json")
cfg_path = hf_hub_download(repo, "configs/gpt6_full.yaml")

cfg = yaml.safe_load(open(cfg_path))["model"]
model = GPT(**cfg)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

tok = SubwordTokenizer(byte_level=True)
tok.load(tok_path)

print(generate(model, tok, "The history of science", max_new_tokens=60, temperature=0.8, top_k=40, top_p=0.95, repetition_penalty=1.15))
```

---

## Testing

```bash
pytest -q
```
