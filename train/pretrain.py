import math
import os
import sys
import time
import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import FrontierSLM, ModelConfig

# --- Hyperparameters (Tuned for 126M MLM) ---
BATCH_SIZE = 4            # Safe for 6-8 GB VRAM at 1024 context; bump to 8 if you have 12+ GB
GRAD_ACCUM_STEPS = 16     # Effective batch = 64 sequences (~65.5k tokens/step)
MAX_STEPS = 5000          # ~327M tokens seen (~1.6 epochs on a 200M-token shard)
WARMUP_STEPS = 200
MAX_LR = 3e-4             # Slightly lower LR for 126M stability
MIN_LR = 3e-5
EVAL_INTERVAL = 250
EVAL_ITERS = 20

LATEST_CKPT = "checkpoints/mlm_latest.pt"
BEST_CKPT = "checkpoints/mlm_best.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16

os.makedirs("checkpoints", exist_ok=True)

# --- Load Memory-Mapped Shards ---
train_data = np.memmap("data/shards/train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap("data/shards/val.bin", dtype=np.uint16, mode="r")
tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

cfg = ModelConfig()
model = FrontierSLM(cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, betas=(0.9, 0.95), weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

start_step = 0
best_val_loss = float("inf")

# --- Auto-Resume if a checkpoint exists ---
if os.path.exists(LATEST_CKPT):
    ckpt = torch.load(LATEST_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    start_step = ckpt["step"]
    best_val_loss = ckpt["best_val_loss"]
    print(f"Resumed MLM from step {start_step} (Best Val Loss: {best_val_loss:.4f})")
else:
    print(f"Starting fresh 126M MLM ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params) on {device} ({dtype})")


def get_batch(split: str):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - cfg.max_seq_len - 1, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy(data[i : i + cfg.max_seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + cfg.max_seq_len].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def get_lr(step: int):
    if step < WARMUP_STEPS:
        return MAX_LR * (step + 1) / WARMUP_STEPS
    if step >= MAX_STEPS:
        return MIN_LR
    decay_ratio = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split)
            with torch.amp.autocast(device_type=device, dtype=dtype):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


@torch.no_grad()
def sample_text(prompt="The history of artificial intelligence begins"):
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=60, temperature=0.8, top_k=40)
    model.train()
    return tokenizer.decode(out[0].tolist())


# --- Main Pre-Training Loop ---
t0 = time.time()

for step in range(start_step, MAX_STEPS + 1):
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # Periodic Evaluation & Checkpointing
    if step % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        dt = time.time() - t0
        print(f"\nStep {step:4d}/{MAX_STEPS} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | LR: {lr:.2e} | Time: {dt:.1f}s")
        print(f"Sample: {sample_text()}\n")

        # Save latest for auto-resume
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": cfg,
            "step": step,
            "best_val_loss": min(best_val_loss, losses["val"]),
        }, LATEST_CKPT)

        # Save best model separately
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            torch.save({
                "model": model.state_dict(),
                "config": cfg,
                "step": step,
                "val_loss": best_val_loss,
            }, BEST_CKPT)
        t0 = time.time()

    if step == MAX_STEPS:
        break

    optimizer.zero_grad(set_to_none=True)
    for _ in range(GRAD_ACCUM_STEPS):
        x, y = get_batch("train")
        with torch.amp.autocast(device_type=device, dtype=dtype):
            _, loss = model(x, y)
            loss = loss / GRAD_ACCUM_STEPS
        scaler.scale(loss).backward()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

print(f"MLM pre-training finished! Best Val Loss: {best_val_loss:.4f} saved to {BEST_CKPT}")