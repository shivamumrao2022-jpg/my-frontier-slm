import inspect
import math
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import FrontierSLM, ModelConfig

# --- DDP & Hardware Auto-Setup ---
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
DDP_ENABLED = WORLD_SIZE > 1
IS_MASTER = RANK == 0

if DDP_ENABLED:
    torch.cuda.set_device(LOCAL_RANK)
    dist.init_process_group(backend="nccl")
    device = f"cuda:{LOCAL_RANK}"
    device_type = "cuda"
elif torch.cuda.is_available():
    device = "cuda:0"
    device_type = "cuda"
else:
    device = "cpu"
    device_type = "cpu"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16

vram_gb = (
    torch.cuda.get_device_properties(LOCAL_RANK).total_memory / (1024 ** 3)
    if device_type == "cuda"
    else 0.0
)

# --- Hyperparameters (Exact 64-sequence / 65,536-token effective batch) ---
EFFECTIVE_BATCH_SIZE = 64
default_bs = 8 if vram_gb >= 13.0 else 4
default_ckpt = 0 if vram_gb >= 13.0 else 1

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", default_bs))
USE_CHECKPOINT = bool(int(os.environ.get("USE_CHECKPOINT", default_ckpt)))
USE_COMPILE = bool(int(os.environ.get("USE_COMPILE", 1 if device_type == "cuda" else 0)))
assert EFFECTIVE_BATCH_SIZE % (BATCH_SIZE * WORLD_SIZE) == 0, (
    f"EFFECTIVE_BATCH_SIZE ({EFFECTIVE_BATCH_SIZE}) must be divisible by BATCH_SIZE*WORLD_SIZE ({BATCH_SIZE*WORLD_SIZE})"
)
GRAD_ACCUM_STEPS = EFFECTIVE_BATCH_SIZE // (BATCH_SIZE * WORLD_SIZE)

MAX_STEPS = int(os.environ.get("MAX_STEPS", 5000))
WARMUP_STEPS = 200
MAX_LR = 3e-4
MIN_LR = 3e-5
EVAL_INTERVAL = 250
LOG_INTERVAL = int(os.environ.get("LOG_INTERVAL", 50))
EVAL_ITERS = 20
MAX_RUN_MINUTES = float(os.environ.get("MAX_RUN_MINUTES", 660))  # 11h safe exit before Kaggle 12h cap

LATEST_CKPT = "checkpoints/mlm_latest.pt"
BEST_CKPT = "checkpoints/mlm_best.pt"

os.makedirs("checkpoints", exist_ok=True)

# Distinct RNG per rank so GPU 0 and GPU 1 never sample identical batches
rng = np.random.default_rng(1337 + RANK)
torch.manual_seed(1337 + RANK)

# --- Load Memory-Mapped Shards ---
train_data = np.memmap("data/shards/train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap("data/shards/val.bin", dtype=np.uint16, mode="r")
tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json") if IS_MASTER else None

cfg = ModelConfig(use_checkpoint=USE_CHECKPOINT)
raw_model = FrontierSLM(cfg).to(device)

use_fused = (
    device_type == "cuda"
    and "fused" in inspect.signature(torch.optim.AdamW).parameters
)
optimizer = torch.optim.AdamW(
    raw_model.parameters(),
    lr=MAX_LR,
    betas=(0.9, 0.95),
    weight_decay=0.1,
    fused=use_fused,
)
scaler = torch.amp.GradScaler("cuda", enabled=(device_type == "cuda" and not use_bf16))

start_step = 0
best_val_loss = float("inf")

# --- Auto-Resume BEFORE compile/DDP so state_dict keys match cleanly ---
if os.path.exists(LATEST_CKPT):
    ckpt = torch.load(LATEST_CKPT, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    for state in optimizer.state.values():
        if "step" in state and torch.is_tensor(state["step"]):
            state["step"] = state["step"].to(
                device=device if use_fused else "cpu", dtype=torch.float32
            )
    if ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    start_step = ckpt["step"]
    best_val_loss = ckpt["best_val_loss"]
    if IS_MASTER:
        print(
            f"Resumed MLM from step {start_step} (Best Val Loss: {best_val_loss:.4f})",
            flush=True,
        )
elif IS_MASTER:
    params_m = sum(p.numel() for p in raw_model.parameters()) / 1e6
    print(f"Starting fresh {params_m:.2f}M MLM", flush=True)

if IS_MASTER:
    gpu_name = torch.cuda.get_device_name(LOCAL_RANK) if device_type == "cuda" else "CPU"
    print(
        f"Config | GPUs: {WORLD_SIZE}x {gpu_name} ({vram_gb:.1f}GB) | dtype: {dtype} | "
        f"B={BATCH_SIZE} x accum={GRAD_ACCUM_STEPS} x {WORLD_SIZE} = {EFFECTIVE_BATCH_SIZE} "
        f"({EFFECTIVE_BATCH_SIZE * cfg.max_seq_len:,} tok/step) | "
        f"ckpt={USE_CHECKPOINT} | fused_adam={use_fused} | compile={USE_COMPILE}",
        flush=True,
    )

# --- Wrap with torch.compile and DDP ---
train_model = raw_model
if USE_COMPILE:
    try:
        train_model = torch.compile(train_model)
    except Exception as e:
        if IS_MASTER:
            print(f"torch.compile disabled due to: {e}", flush=True)
        train_model = raw_model

if DDP_ENABLED:
    train_model = DDP(train_model, device_ids=[LOCAL_RANK])


def get_batch(split: str):
    data = train_data if split == "train" else val_data
    ix = rng.integers(0, len(data) - cfg.max_seq_len - 1, size=BATCH_SIZE)
    chunk = np.empty((BATCH_SIZE, cfg.max_seq_len + 1), dtype=np.int64)
    for b, i in enumerate(ix):
        chunk[b] = data[i : i + cfg.max_seq_len + 1]
    t = torch.from_numpy(chunk)
    if device_type == "cuda":
        t = t.pin_memory().to(device, non_blocking=True)
    else:
        t = t.to(device)
    return t[:, :-1], t[:, 1:]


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
    raw_model.eval()
    iters_per_rank = max(1, EVAL_ITERS // WORLD_SIZE)
    out = {}
    for split in ["train", "val"]:
        loss_sum = torch.zeros(1, device=device)
        for _ in range(iters_per_rank):
            x, y = get_batch(split)
            with torch.amp.autocast(device_type=device_type, dtype=dtype):
                _, loss = raw_model(x, y)
            loss_sum += loss.detach()
        loss_mean = loss_sum / iters_per_rank
        if DDP_ENABLED:
            dist.all_reduce(loss_mean, op=dist.ReduceOp.AVG)
        out[split] = loss_mean.item()
    raw_model.train()
    return out


@torch.no_grad()
def sample_text(prompt="The history of artificial intelligence begins"):
    raw_model.eval()
    ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device_type, dtype=dtype):
        out = raw_model.generate(ids, max_new_tokens=60, temperature=0.8, top_k=40)
    raw_model.train()
    return tokenizer.decode(out[0].tolist())


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_latest(step, b_val):
    if IS_MASTER:
        atomic_save(
            {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
                "step": step,
                "best_val_loss": b_val,
            },
            LATEST_CKPT,
        )
    if DDP_ENABLED:
        dist.barrier()


# --- Main Pre-Training Loop ---
run_start = time.time()
t_eval = time.time()
t_log = time.time()
steps_since_log = 0

for step in range(start_step, MAX_STEPS + 1):
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # Periodic Evaluation & Checkpointing
    if step % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        if IS_MASTER:
            dt = time.time() - t_eval
            print(
                f"\nStep {step:4d}/{MAX_STEPS} | Train Loss: {losses['train']:.4f} | "
                f"Val Loss: {losses['val']:.4f} | LR: {lr:.2e} | Eval Block Time: {dt:.1f}s",
                flush=True,
            )
            print(f"Sample: {sample_text()}\n", flush=True)

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            if IS_MASTER:
                atomic_save(
                    {
                        "model": raw_model.state_dict(),
                        "config": cfg,
                        "step": step,
                        "val_loss": best_val_loss,
                    },
                    BEST_CKPT,
                )

        save_latest(step, best_val_loss)
        t_eval = time.time()
        t_log = time.time()
        steps_since_log = 0

    if step == MAX_STEPS:
        break

    # Safe time-guard exit (prevents Kaggle 12h timeout from losing work)
    stop_flag = torch.tensor(
        [1 if (IS_MASTER and (time.time() - run_start) / 60.0 >= MAX_RUN_MINUTES) else 0],
        device=device,
    )
    if DDP_ENABLED:
        dist.broadcast(stop_flag, src=0)
    if stop_flag.item() == 1:
        if IS_MASTER:
            print(
                f"\nTime limit ({MAX_RUN_MINUTES:.0f}m) reached at step {step}. Saving & exiting cleanly.",
                flush=True,
            )
        save_latest(step, best_val_loss)
        break

    optimizer.zero_grad(set_to_none=True)
    loss_accum = 0.0
    for micro_step in range(GRAD_ACCUM_STEPS):
        x, y = get_batch("train")
        sync_ctx = (
            train_model.no_sync()
            if (DDP_ENABLED and micro_step < GRAD_ACCUM_STEPS - 1)
            else nullcontext()
        )
        with sync_ctx:
            with torch.amp.autocast(device_type=device_type, dtype=dtype):
                _, loss = train_model(x, y)
                loss = loss / GRAD_ACCUM_STEPS
            loss_accum += loss.detach().item()
            scaler.scale(loss).backward()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    steps_since_log += 1
    if LOG_INTERVAL > 0 and (step + 1) % LOG_INTERVAL == 0 and (step + 1) % EVAL_INTERVAL != 0:
        if IS_MASTER:
            dt = time.time() - t_log
            sec_per_step = dt / max(steps_since_log, 1)
            tok_per_sec = (EFFECTIVE_BATCH_SIZE * cfg.max_seq_len) / max(sec_per_step, 1e-6)
            eta_hrs = ((MAX_STEPS - (step + 1)) * sec_per_step) / 3600.0
            vram_peak = (
                torch.cuda.max_memory_allocated(LOCAL_RANK) / (1024 ** 3)
                if device_type == "cuda"
                else 0.0
            )
            print(
                f"Step {step+1:4d}/{MAX_STEPS} | loss: {loss_accum:.4f} | "
                f"{sec_per_step:.2f}s/step | {tok_per_sec:,.0f} tok/s | "
                f"VRAM: {vram_peak:.1f}GB | ETA: {eta_hrs:.2f}h",
                flush=True,
            )
        t_log = time.time()
        steps_since_log = 0

if IS_MASTER:
    print(f"Done! Best Val Loss: {best_val_loss:.4f} saved to {BEST_CKPT}", flush=True)

if DDP_ENABLED:
    dist.destroy_process_group()
