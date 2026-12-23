import os
import sys
import time
import torch
from tokenizers import Tokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import FrontierSLM

# Usage: python eval/test_mlm.py [optional_checkpoint_path]
CKPT_PATH = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/mlm_best.pt"
MAX_NEW_TOKENS = 120
TEMPERATURE = 0.8
TOP_K = 40

device = "cuda" if torch.cuda.is_available() else "cpu"
use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16

if not os.path.exists(CKPT_PATH):
    print(f"Checkpoint not found: {CKPT_PATH}")
    sys.exit(1)

print(f"Loading {CKPT_PATH} on {device}...")
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
cfg = ckpt["config"]

model = FrontierSLM(cfg).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
eos_id = tokenizer.token_to_id("<|endoftext|>")

params = sum(p.numel() for p in model.parameters()) / 1e6
step = ckpt.get("step", "?")
val_loss = ckpt.get("val_loss", ckpt.get("best_val_loss", float("nan")))
print(f"Ready! | {params:.2f}M params | Step: {step} | Val Loss: {val_loss:.4f} | dtype: {dtype}")
print("Enter a sentence starter (base model = text completion, not chat). Type 'quit' to exit.\n")

while True:
    try:
        prompt = input("Prompt > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        break

    if prompt.lower() in {"quit", "exit"}:
        break
    if not prompt:
        continue

    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        print("(Could not encode prompt — try another.)\n")
        continue

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    t0 = time.time()
    with torch.amp.autocast(device_type=device, dtype=dtype):
        out = model.generate(
            idx,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K,
        )
    dt = time.time() - t0

    raw_new_ids = out[0, len(prompt_ids):].tolist()
    stopped_eos = False
    if eos_id is not None and eos_id in raw_new_ids:
        new_ids = raw_new_ids[: raw_new_ids.index(eos_id)]
        stopped_eos = True
    else:
        new_ids = raw_new_ids

    tok_per_sec = len(raw_new_ids) / max(dt, 1e-6)
    full_text = tokenizer.decode(prompt_ids + new_ids, skip_special_tokens=False)

    eos_note = " | stopped at <|endoftext|>" if stopped_eos else ""
    print(f"\n--- Output ({len(new_ids)} tokens | {tok_per_sec:.1f} tok/s{eos_note}) ---")
    print(full_text)
    print("-" * 60 + "\n")