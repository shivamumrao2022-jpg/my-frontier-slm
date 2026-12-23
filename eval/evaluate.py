import os
import sys
import torch
from tokenizers import Tokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import FrontierSLM

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

# Load your trained checkpoint
ckpt = torch.load("checkpoints/best_model.pt", map_location=device, weights_only=False)
model = FrontierSLM(ckpt["config"]).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

print(f"Loaded checkpoint from step {ckpt['step']} (Val Loss: {ckpt['val_loss']:.4f})")
print("Type a prompt to continue text, or 'quit' to exit.\n")

while True:
    prompt = input("Prompt > ").strip()
    if prompt.lower() in {"quit", "exit"}:
        break
    if not prompt:
        continue

    ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=120, temperature=0.8, top_k=40)
    print("\n" + tokenizer.decode(out[0].tolist()) + "\n")