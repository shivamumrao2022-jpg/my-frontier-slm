# Kestrel-126M

A **125.86M-parameter** decoder-only Transformer Small Language Model built from scratch in PyTorch, engineered for pre-training on consumer GPUs (8 GB VRAM) and multi-GPU cloud instances (Kaggle `T4 x2` DDP).

---

## Architecture

Kestrel-126M implements a modern pre-norm Transformer architecture with zero external model dependencies:

| Component | Configuration |
| :--- | :--- |
| **Parameters** | ~125.86M (weight-tied embeddings) |
| **Layers (`n_layers`)** | 18 |
| **Model Dimension (`d_model`)** | 768 |
| **Attention** | Grouped-Query Attention — 12 query heads, 4 KV heads (`head_dim = 64`) |
| **Feed-Forward** | SwiGLU (`hidden_dim = 2048`, multiple of 64) |
| **Positional Encoding** | Rotary Position Embeddings (RoPE, $\theta = 10000$) |
| **Normalization** | Pre-norm RMSNorm (`F.rms_norm` when available) |
| **Attention Kernel** | PyTorch `scaled_dot_product_attention` (causal) |
| **Context Length** | 1,024 tokens |
| **Vocabulary** | 16,384-token custom BPE (`tokenizers`) |

---

## Repository Structure

```text
kestrel-126m/
├── model/
│   └── transformer.py      # ModelConfig, GQA, RoPE, SwiGLU, RMSNorm, Transformer
├── train/
│   ├── pretrain.py         # Single-GPU & DDP pre-training with auto-resume & time guard
│   └── sft.py              # Supervised Fine-Tuning pipeline
├── eval/
│   ├── test_mlm.py         # Checkpoint text generation test
│   ├── evaluate.py         # Evaluation script
│   ├── chat.py             # Interactive inference / chat
│   └── visualize.py        # Training metrics & visualization
├── data/shards/            # Binary uint16 memmap shards (train.bin, val.bin) [gitignored]
├── tokenizer/              # Custom BPE tokenizer (tokenizer.json) [gitignored]
└── checkpoints/            # Saved weights (mlm_latest.pt, mlm_best.pt) [gitignored]
