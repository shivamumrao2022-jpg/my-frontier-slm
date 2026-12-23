import os
import sys
import time
import random
import torch
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import FrontierSLM

# --- Hyperparameters ---
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 4
EPOCHS = 2
LR = 5e-5
MAX_EXAMPLES = 5000  # Fast SFT run (~3-5 mins on GPU)

device = "cuda" if torch.cuda.is_available() else "cpu"
use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16

tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
pad_id = tokenizer.token_to_id("<|pad|>")
eos_id = tokenizer.token_to_id("<|endoftext|>")

# Load your pre-trained base model
ckpt = torch.load("checkpoints/best_model.pt", map_location=device, weights_only=False)
cfg = ckpt["config"]
model = FrontierSLM(cfg).to(device)
model.load_state_dict(ckpt["model"])
print(f"Loaded base model from step {ckpt['step']} (Val Loss: {ckpt['val_loss']:.4f})")

# Load clean, open-source instruction/Q&A dataset
print("Loading databricks-dolly-15k...")
raw_ds = load_dataset("databricks/databricks-dolly-15k", split="train")

# Tokenize & build assistant-only loss masks
samples = []
for row in raw_ds:
    if len(samples) >= MAX_EXAMPLES:
        break
    instruction = row["instruction"].strip()
    context = row["context"].strip()
    response = row["response"].strip()
    if not instruction or not response:
        continue

    prompt = f"<|user|>{instruction}" + (f"\n{context}" if context else "") + "<|assistant|>"
    prompt_ids = tokenizer.encode(prompt).ids
    resp_ids = tokenizer.encode(response).ids + [eos_id]

    full_ids = (prompt_ids + resp_ids)[: cfg.max_seq_len]
    if len(full_ids) <= len(prompt_ids) + 1:
        continue  # Skip if prompt alone fills the context window

    # Shift for next-token prediction; mask prompt tokens with -100
    x = full_ids[:-1]
    y = full_ids[1:]
    prompt_len = len(prompt_ids)
    y = [-100 if i < prompt_len - 1 else tok for i, tok in enumerate(y)]
    samples.append((x, y))

print(f"Prepared {len(samples)} SFT chat examples.")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))


def collate(batch):
    max_len = max(len(x) for x, _ in batch)
    xs, ys = [], []
    for x, y in batch:
        pad_len = max_len - len(x)
        xs.append(x + [pad_id] * pad_len)
        ys.append(y + [-100] * pad_len)
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


# --- SFT Training Loop ---
model.train()
t0 = time.time()
step = 0

for epoch in range(1, EPOCHS + 1):
    random.shuffle(samples)
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0

    for i in range(0, len(samples), BATCH_SIZE):
        batch = samples[i : i + BATCH_SIZE]
        if len(batch) < 2:
            continue
        x, y = collate(batch)

        with torch.amp.autocast(device_type=device, dtype=dtype):
            _, loss = model(x, y)
            loss = loss / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()
        running_loss += loss.item()

        if ((i // BATCH_SIZE) + 1) % GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % 50 == 0:
                print(f"Epoch {epoch}/{EPOCHS} | Step {step:4d} | SFT Loss: {running_loss:.4f} | Time: {time.time() - t0:.1f}s")
            running_loss = 0.0

torch.save({
    "model": model.state_dict(),
    "config": cfg,
    "step": step,
}, "checkpoints/sft_model.pt")
print("SFT complete! Saved chatbot checkpoint to checkpoints/sft_model.pt")